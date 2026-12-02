"""Runner for balanced dynamics plus a safe zero-init graph adapter."""

import argparse
import logging
import os

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import yaml
from sklearn.metrics import accuracy_score, f1_score
from torch.optim import AdamW
from tqdm import tqdm
from transformers import get_linear_schedule_with_warmup

try:
    from box import Box
except ImportError:
    from src.common import DictToObject as Box

from src.common import set_seed
from src.model import SITCL
from src.preprocess import DataProcessor


WORLD_PREFIXES = (
    "action_encoder.",
    "action_norm.",
    "dynamics.",
    "dynamic_gate.",
    "participant_embedding.",
    "participant_norm.",
    "participant_gate.",
)
GRAPH_PREFIXES = ("dialogue_gcn.",)


def is_optional_bert_buffer(name):
    return name.endswith("embeddings.position_ids") or name.endswith(
        "embeddings.token_type_ids"
    )


def move_to_device(value, device):
    if torch.is_tensor(value):
        return value.to(device, non_blocking=True)
    if isinstance(value, dict):
        return {k: move_to_device(v, device) for k, v in value.items()}
    if isinstance(value, list):
        return [move_to_device(v, device) for v in value]
    if isinstance(value, tuple):
        return tuple(move_to_device(v, device) for v in value)
    return value


def load_state_dict_compat(path, device, expected_keys=None):
    """Load tensor checkpoints and ignore only known optional BERT buffers."""
    try:
        checkpoint = torch.load(
            path,
            map_location=device,
            weights_only=True,
        )
    except TypeError:
        # PyTorch versions before ``weights_only`` was introduced.
        checkpoint = torch.load(path, map_location=device)
    if isinstance(checkpoint, dict) and "model_state_dict" in checkpoint:
        checkpoint = checkpoint["model_state_dict"]
    elif isinstance(checkpoint, dict) and "state_dict" in checkpoint:
        checkpoint = checkpoint["state_dict"]

    if expected_keys is not None:
        expected_keys = set(expected_keys)
        optional_bert_buffers = {
            key for key in checkpoint if is_optional_bert_buffer(key)
        }
        removed = sorted(optional_bert_buffers - expected_keys)
        if removed:
            checkpoint = dict(checkpoint)
            for key in removed:
                checkpoint.pop(key)
            logging.info(
                "Ignored optional checkpoint buffer(s): %s",
                ", ".join(removed),
            )
    return checkpoint


class Main:
    def __init__(self, args):
        with open("src/config.yaml", "r", encoding="utf-8") as file:
            config = Box(yaml.load(file, Loader=yaml.FullLoader))

        # Explicit CLI defaults reproduce the original 45.44 run settings and
        # intentionally override newer experimental values in config.yaml.
        for key, value in vars(args).items():
            if value is not None:
                setattr(config, key, value)

        self.config = config
        run_name = config.time or "default"
        result_root = (
            f"./result/{config.model_type}_{config.ablation}_{run_name}"
        )
        self.log_dir = os.path.join(result_root, "log")
        self.pred_dir = os.path.join(result_root, "pred")
        self.save_dir = os.path.join(result_root, "save")
        for directory in (self.log_dir, self.pred_dir, self.save_dir):
            os.makedirs(directory, exist_ok=True)

        self.pred_file = os.path.join(self.pred_dir, f"{config.seed}.csv")
        self.best_model_path = os.path.join(
            self.save_dir, f"best_model_seed{config.seed}.pth"
        )
        self._init_logger()

        set_seed(int(config.seed))
        self.config.device = torch.device(
            f"cuda:{config.cuda_index}"
            if torch.cuda.is_available()
            else "cpu"
        )
        self.best_epoch = 0
        self.best_dev_f1 = float("-inf")
        self.warm_started = False

    def _init_logger(self):
        for handler in logging.root.handlers[:]:
            logging.root.removeHandler(handler)
        formatter = logging.Formatter(
            "%(asctime)s - %(levelname)s - %(message)s"
        )
        log_path = os.path.join(
            self.log_dir,
            f"{self.config.seed}.log",
        )
        file_handler = logging.FileHandler(
            log_path,
            mode="w",
            encoding="utf-8",
        )
        file_handler.setFormatter(formatter)
        console_handler = logging.StreamHandler()
        console_handler.setFormatter(formatter)
        logger = logging.getLogger()
        logger.setLevel(logging.INFO)
        logger.addHandler(file_handler)
        logger.addHandler(console_handler)
        logging.info("日志系统初始化完成")
        logging.info("日志文件路径: %s", log_path)

    @staticmethod
    def get_metrics(trues, predictions):
        labels = [0, 1, 2]
        per_class = f1_score(
            trues,
            predictions,
            labels=labels,
            average=None,
            zero_division=0,
        )
        macro_f1 = f1_score(
            trues,
            predictions,
            labels=labels,
            average="macro",
            zero_division=0,
        )
        favor, against, neutral = per_class.tolist()
        return {
            "macro_f1": macro_f1,
            "favor": favor,
            "against": against,
            "neutral": neutral,
            "f_avg": (favor + against) / 2.0,
            "accuracy": accuracy_score(trues, predictions),
        }

    def train_iter(self):
        self.model.train()
        total_loss = 0.0
        component_sums = {}
        transition_count = 0

        for data in tqdm(self.trainLoader, desc="train"):
            data = move_to_device(data, self.config.device)
            self.optimizer.zero_grad(set_to_none=True)
            loss, _, _ = self.model(**data)
            if not torch.isfinite(loss):
                raise FloatingPointError(
                    f"Non-finite training loss: {loss.item()}"
                )
            loss.backward()
            nn.utils.clip_grad_norm_(
                (
                    parameter
                    for parameter in self.model.parameters()
                    if parameter.requires_grad
                ),
                float(self.config.max_grad_norm),
            )
            self.optimizer.step()
            self.scheduler.step()
            total_loss += float(loss.item())

            for name, value in self.model.last_loss_components.items():
                component_sums[name] = component_sums.get(name, 0.0) + float(
                    value.detach().cpu().item()
                )
            transition_count += int(self.model.last_valid_transition_count)

        steps = max(1, len(self.trainLoader))
        components = {
            name: value / steps for name, value in component_sums.items()
        }
        components["transitions_per_batch"] = transition_count / steps
        return total_loss / steps, components

    @staticmethod
    def _doc_ids(data, count, start_index):
        if "doc_id" not in data:
            return list(range(start_index, start_index + count))
        values = data["doc_id"]
        if torch.is_tensor(values):
            return values.detach().cpu().reshape(-1).tolist()
        if isinstance(values, np.ndarray):
            return values.reshape(-1).tolist()
        if isinstance(values, (list, tuple)):
            return list(values)
        return [values]

    def evaluate_iter(self, mode, write_predictions=False):
        if mode == "dev":
            data_loader = self.devLoader
        elif mode == "test":
            data_loader = self.testLoader
        else:
            raise ValueError(f"Unknown evaluation mode: {mode}")

        self.model.eval()
        total_loss = 0.0
        trues = []
        selected_predictions = []
        observed_predictions = []
        predicted_predictions = []
        doc_ids = []

        with torch.no_grad():
            for data in tqdm(data_loader, desc=mode):
                data = move_to_device(data, self.config.device)
                loss, selected_logits, labels = self.model(**data)
                total_loss += float(loss.item())

                labels_cpu = labels.reshape(-1).detach().cpu()
                selected = selected_logits.argmax(dim=-1).detach().cpu()
                observed = (
                    self.model.last_observed_logits.argmax(dim=-1).cpu()
                )
                predicted = (
                    self.model.last_predicted_logits.argmax(dim=-1).cpu()
                )

                trues.extend(labels_cpu.tolist())
                selected_predictions.extend(selected.tolist())
                observed_predictions.extend(observed.tolist())
                predicted_predictions.extend(predicted.tolist())
                doc_ids.extend(
                    self._doc_ids(data, labels_cpu.numel(), len(doc_ids))
                )

        result = {
            "loss": total_loss / max(1, len(data_loader)),
            "selected": self.get_metrics(trues, selected_predictions),
            "observed": self.get_metrics(trues, observed_predictions),
            "predicted": self.get_metrics(trues, predicted_predictions),
        }

        if write_predictions:
            pd.DataFrame(
                {
                    "doc_id": doc_ids,
                    "true": trues,
                    "pred": selected_predictions,
                    "pred_observed": observed_predictions,
                    "pred_predicted": predicted_predictions,
                }
            ).to_csv(self.pred_file, index=False)
        return result

    @staticmethod
    def _is_no_decay(name):
        return name.endswith(".bias") or "LayerNorm.weight" in name

    @staticmethod
    def _scope(name):
        if name.startswith("bert."):
            return "bert"
        if any(name.startswith(prefix) for prefix in GRAPH_PREFIXES):
            return "gcn"
        if any(name.startswith(prefix) for prefix in WORLD_PREFIXES):
            return "world"
        return "other"

    def load_initial_checkpoint(self):
        """Warm-start every old module and leave only the new adapter missing."""
        path = str(getattr(self.config, "init_checkpoint", "") or "")
        if not path:
            return False
        if os.path.isdir(path):
            raise IsADirectoryError(
                "--init_checkpoint must point to a .pth file, not a directory: "
                f"{path}"
            )
        if not os.path.isfile(path):
            raise FileNotFoundError(path)

        state = load_state_dict_compat(
            path,
            self.config.device,
            expected_keys=self.model.state_dict().keys(),
        )
        incompatible = self.model.load_state_dict(state, strict=False)
        missing = sorted(incompatible.missing_keys)
        unexpected = sorted(incompatible.unexpected_keys)
        illegal_missing = [
            key
            for key in missing
            if not key.startswith(GRAPH_PREFIXES)
            and not is_optional_bert_buffer(key)
        ]
        illegal_unexpected = [
            key for key in unexpected if not is_optional_bert_buffer(key)
        ]
        if illegal_missing or illegal_unexpected:
            raise RuntimeError(
                "Initial checkpoint is not the original compatible SITPCL/"
                "balanced_multi_dyn model. "
                f"Missing non-graph keys: {illegal_missing}; "
                f"unexpected keys: {illegal_unexpected}"
            )

        self.warm_started = True
        logging.info(
            "Warm-started original modules | loaded=%d | new_graph_keys=%d | "
            "source=%s",
            len(state) - len(unexpected),
            len([key for key in missing if key.startswith(GRAPH_PREFIXES)]),
            path,
        )
        return True

    def load_optimizer(self):
        learning_rates = {
            "bert": float(self.config.bert_lr),
            "other": float(self.config.other_lr),
            "world": float(self.config.world_lr),
            "gcn": float(self.config.gcn_lr),
        }
        weight_decay = float(self.config.weight_decay)
        groups = {
            (scope, decay): []
            for scope in ("bert", "other", "world", "gcn")
            for decay in (True, False)
        }
        counts = {"bert": 0, "other": 0, "world": 0, "gcn": 0}

        for name, parameter in self.model.named_parameters():
            if not parameter.requires_grad:
                continue
            scope = self._scope(name)
            decay = not self._is_no_decay(name)
            groups[(scope, decay)].append(parameter)
            counts[scope] += parameter.numel()

        optimizer_groups = []
        # Preserve original baseline group order; append world groups last.
        for scope, decay in (
            ("bert", True),
            ("bert", False),
            ("other", True),
            ("other", False),
            ("world", True),
            ("world", False),
            ("gcn", True),
            ("gcn", False),
        ):
            parameters = groups[(scope, decay)]
            if parameters:
                optimizer_groups.append(
                    {
                        "params": parameters,
                        "weight_decay": weight_decay if decay else 0.0,
                        "lr": learning_rates[scope],
                    }
                )

        self.optimizer = AdamW(
            optimizer_groups,
            eps=float(self.config.adam_epsilon),
        )
        total_steps = int(self.config.epoch_size) * len(self.trainLoader)
        self.scheduler = get_linear_schedule_with_warmup(
            self.optimizer,
            num_warmup_steps=int(self.config.warmup_steps),
            num_training_steps=total_steps,
        )
        logging.info(
            "Trainable parameters | bert=%d | other=%d | world=%d | gcn=%d",
            counts["bert"],
            counts["other"],
            counts["world"],
            counts["gcn"],
        )
        logging.info(
            "Settings | ablation=%s | seed=%d | bert_lr=%g | other_lr=%g | "
            "world_lr=%g | gcn_lr=%g | weight_decay=%g | alpha=%g | "
            "beta=%g | gamma=%g | "
            "dyn_cos_weight=%g | edge_balance_power=%g | "
            "branch_weight=%g | branch_margin=%g | use_gcn=%s | "
            "gcn_hidden=%d | gcn_scale=%g | gcn_dropout=%g | "
            "freeze_bert=%s | "
            "epochs=%d | patience=%d | warmup_steps=%d",
            self.config.ablation,
            int(self.config.seed),
            learning_rates["bert"],
            learning_rates["other"],
            learning_rates["world"],
            learning_rates["gcn"],
            weight_decay,
            float(self.config.alpha),
            float(self.config.beta),
            float(self.config.gamma),
            float(self.config.dyn_cos_weight),
            float(self.config.edge_balance_power),
            float(self.config.branch_weight),
            float(self.config.branch_margin),
            bool(self.model.use_gcn),
            int(self.config.gcn_hidden),
            float(self.config.gcn_scale),
            float(self.config.gcn_dropout),
            bool(self.config.freeze_bert),
            int(self.config.epoch_size),
            int(self.config.patience),
            int(self.config.warmup_steps),
        )

    @staticmethod
    def _format_components(components):
        return (
            f"observed_ce={components.get('observed_ce', 0.0):.4f} | "
            f"target_cl={components.get('target_cl', 0.0):.4f} | "
            f"dynamics={components.get('dynamics', 0.0):.4f} | "
            f"smooth_l1={components.get('smooth_l1', 0.0):.4f} | "
            f"cosine={components.get('cosine', 0.0):.4f} | "
            f"predicted_ce={components.get('predicted_ce', 0.0):.4f} | "
            f"gate={components.get('gate_mean', 0.0):.4f} | "
            f"edge_freq={components.get('edge_frequency_mean', 0.0):.4f} | "
            f"edge_weight="
            f"{components.get('edge_balance_weight_mean', 0.0):.4f} | "
            f"branch_loss={components.get('branch_loss', 0.0):.4f} | "
            f"true_branch_dist="
            f"{components.get('true_branch_distance', 0.0):.4f} | "
            f"wrong_branch_dist="
            f"{components.get('wrong_branch_distance', 0.0):.4f} | "
            f"branch_gap={components.get('branch_gap', 0.0):.4f} | "
            f"branch_win={components.get('branch_win_rate', 0.0):.4f} | "
            f"branch_pairs/batch="
            f"{components.get('branch_pair_count', 0.0):.2f} | "
            f"graph_delta="
            f"{components.get('graph_correction_mean', 0.0):.6f} | "
            f"valid_transitions/batch="
            f"{components.get('transitions_per_batch', 0.0):.2f}"
        )

    def train(self):
        bad_epochs = 0
        patience = int(self.config.patience)
        min_delta = float(self.config.min_delta)

        for epoch in range(1, int(self.config.epoch_size) + 1):
            train_loss, components = self.train_iter()
            dev = self.evaluate_iter("dev")
            selected = dev["selected"]
            observed = dev["observed"]
            predicted = dev["predicted"]

            logging.info(
                "Epoch %d/%d | Train loss=%.4f | Dev loss=%.4f | "
                "Macro-F1=%.2f | Favor=%.2f | Against=%.2f | None=%.2f | "
                "F_avg=%.2f | Acc=%.2f | Obs-F1=%.2f | Pred-F1=%.2f",
                epoch,
                int(self.config.epoch_size),
                train_loss,
                dev["loss"],
                100 * selected["macro_f1"],
                100 * selected["favor"],
                100 * selected["against"],
                100 * selected["neutral"],
                100 * selected["f_avg"],
                100 * selected["accuracy"],
                100 * observed["macro_f1"],
                100 * predicted["macro_f1"],
            )
            logging.info(
                "Train components | %s",
                self._format_components(components),
            )

            # A tied score must not overwrite the exact warm-start checkpoint.
            improved = selected["macro_f1"] > self.best_dev_f1 + min_delta
            if improved:
                self.best_dev_f1 = selected["macro_f1"]
                self.best_epoch = epoch
                bad_epochs = 0
                torch.save(self.model.state_dict(), self.best_model_path)
                logging.info(
                    "Saved Dev-best checkpoint | epoch=%d | Dev Macro-F1=%.2f",
                    epoch,
                    100 * self.best_dev_f1,
                )
            else:
                bad_epochs += 1
                logging.info(
                    "No Dev improvement for %d/%d epoch(s)",
                    bad_epochs,
                    patience,
                )

            if bad_epochs >= patience:
                logging.info(
                    "Early stopping | epoch=%d | best epoch=%d",
                    epoch,
                    self.best_epoch,
                )
                break

        best_state = load_state_dict_compat(
            self.best_model_path,
            self.config.device,
            expected_keys=self.model.state_dict().keys(),
        )
        self.model.load_state_dict(best_state, strict=True)
        logging.info(
            "Loaded Dev-best checkpoint | epoch=%d | Dev Macro-F1=%.2f",
            self.best_epoch,
            100 * self.best_dev_f1,
        )

        # TEST is evaluated once, after all selection has finished.
        test = self.evaluate_iter("test", write_predictions=True)
        selected = test["selected"]
        logging.info(
            "FINAL TEST | ablation=%s | best epoch=%d | loss=%.4f | "
            "Macro-F1=%.2f | Favor=%.2f | Against=%.2f | None=%.2f | "
            "F_avg=%.2f | Acc=%.2f | Obs-F1=%.2f | Pred-F1=%.2f",
            self.config.ablation,
            self.best_epoch,
            test["loss"],
            100 * selected["macro_f1"],
            100 * selected["favor"],
            100 * selected["against"],
            100 * selected["neutral"],
            100 * selected["f_avg"],
            100 * selected["accuracy"],
            100 * test["observed"]["macro_f1"],
            100 * test["predicted"]["macro_f1"],
        )

    def forward(self):
        self.trainLoader, self.devLoader, self.testLoader = DataProcessor(
            self.config
        ).get_data()
        self.model = SITCL(self.config).to(self.config.device)
        if self.load_initial_checkpoint():
            initial = self.evaluate_iter("dev")
            selected = initial["selected"]
            observed = initial["observed"]
            predicted = initial["predicted"]
            graph_delta = float(
                self.model.last_loss_components.get(
                    "graph_correction_mean",
                    torch.zeros((), device=self.config.device),
                ).detach().cpu().item()
            )
            logging.info(
                "INITIAL DEV | loss=%.4f | Macro-F1=%.2f | Favor=%.2f | "
                "Against=%.2f | None=%.2f | F_avg=%.2f | Acc=%.2f | "
                "Obs-F1=%.2f | Pred-F1=%.2f | graph_delta=%.8f",
                initial["loss"],
                100 * selected["macro_f1"],
                100 * selected["favor"],
                100 * selected["against"],
                100 * selected["neutral"],
                100 * selected["f_avg"],
                100 * selected["accuracy"],
                100 * observed["macro_f1"],
                100 * predicted["macro_f1"],
                graph_delta,
            )
            if graph_delta != 0.0:
                raise RuntimeError(
                    "Zero-init graph adapter changed the warm-start model "
                    f"before training (graph_delta={graph_delta})"
                )
            expected_initial_dev = getattr(
                self.config, "expected_initial_dev", None
            )
            if expected_initial_dev is not None:
                actual_initial_dev = 100.0 * selected["macro_f1"]
                tolerance = float(self.config.initial_dev_tolerance)
                if abs(actual_initial_dev - expected_initial_dev) > tolerance:
                    raise RuntimeError(
                        "Warm-start reproduction failed before training: "
                        f"expected Dev Macro-F1={expected_initial_dev:.2f}, "
                        f"observed={actual_initial_dev:.2f}, "
                        f"tolerance={tolerance:.4f}"
                    )
                logging.info(
                    "Initial-Dev reproduction audit passed | expected=%.2f | "
                    "observed=%.2f | tolerance=%.4f",
                    expected_initial_dev,
                    actual_initial_dev,
                    tolerance,
                )
            self.best_dev_f1 = selected["macro_f1"]
            self.best_epoch = 0
            torch.save(self.model.state_dict(), self.best_model_path)
            logging.info(
                "Saved warm-start as initial Dev-best | epoch=0 | "
                "Dev Macro-F1=%.2f",
                100 * self.best_dev_f1,
            )
        self.load_optimizer()
        logging.info("Start training")
        self.train()
        logging.info("End training")


def build_parser():
    parser = argparse.ArgumentParser()
    # Original 45.44 baseline defaults.
    parser.add_argument("--bert_lr", type=float, default=1e-5)
    parser.add_argument("--other_lr", type=float, default=1e-5)
    parser.add_argument("--gcn_lr", type=float, default=1e-4)
    parser.add_argument("--weight_decay", type=float, default=1e-6)
    parser.add_argument("--hidden_size", type=int, default=768)
    parser.add_argument("--num_classes", type=int, default=3)
    parser.add_argument("--alpha", type=float, default=1.0)
    parser.add_argument("--tau", type=float, default=0.1)
    parser.add_argument("--cuda_index", type=int, default=0)
    parser.add_argument("--seed", type=int, default=1234)
    parser.add_argument("--debug", action="store_true")
    parser.add_argument("--time", type=str, default="")
    parser.add_argument("--gru_layer", type=int, default=1)
    parser.add_argument("--gru_hidden", type=int, default=768)
    parser.add_argument(
        "--model_type",
        type=str,
        default="BaselineWorldSITPCL",
    )
    parser.add_argument("--plm", type=str, default="roberta")
    parser.add_argument(
        "--bert_dir",
        type=str,
        default="./plm/chinese-roberta-wwm-ext/",
    )

    # Rigorous training protocol.
    parser.add_argument("--epoch_size", type=int, default=20)
    parser.add_argument("--batchsize", type=int, default=16)
    # The original baseline ran all 20 epochs and accepted tied Dev scores.
    parser.add_argument("--patience", type=int, default=20)
    parser.add_argument("--min_delta", type=float, default=0.0)
    parser.add_argument("--max_grad_norm", type=float, default=1.0)
    parser.add_argument("--adam_epsilon", type=float, default=1e-8)
    parser.add_argument("--warmup_steps", type=int, default=0)
    parser.add_argument(
        "--init_checkpoint",
        type=str,
        default="",
        help=(
            "Warm-start from the original no-GCN balanced_multi_dyn .pth "
            "checkpoint. The new graph adapter remains zero-initialized."
        ),
    )
    parser.add_argument(
        "--expected_initial_dev",
        type=float,
        default=None,
        help=(
            "Optional expected warm-start Dev Macro-F1 in percentage points, "
            "for example 41.29. Training stops if reproduction fails."
        ),
    )
    parser.add_argument(
        "--initial_dev_tolerance",
        type=float,
        default=0.02,
        help="Allowed absolute deviation from --expected_initial_dev.",
    )

    # World branch and ablations.
    parser.add_argument(
        "--ablation",
        choices=(
            "no_world",
            "gcn_only",
            "dyn",
            "multi_dyn",
            "balanced_multi_dyn",
            "participant_multi_dyn",
            "balanced_participant_multi_dyn",
            "tree_branch_dyn",
            "full",
        ),
        default="no_world",
    )
    parser.add_argument(
        "--gcn_hidden",
        type=int,
        default=128,
        help="Bottleneck width of the causal graph adapter.",
    )
    parser.add_argument(
        "--gcn_scale",
        type=float,
        default=0.05,
        help="Maximum absolute graph correction per hidden dimension.",
    )
    parser.add_argument(
        "--gcn_dropout",
        type=float,
        default=0.0,
        help="Dropout used inside the causal graph adapter.",
    )
    gcn_group = parser.add_mutually_exclusive_group()
    gcn_group.add_argument(
        "--use_gcn",
        dest="use_gcn",
        action="store_true",
        help="Enable GCN for balanced_multi_dyn.",
    )
    gcn_group.add_argument(
        "--no_gcn",
        dest="use_gcn",
        action="store_false",
        help="Disable GCN and preserve the original model path.",
    )
    parser.set_defaults(use_gcn=False)
    parser.add_argument("--world_lr", type=float, default=1e-4)
    parser.add_argument("--beta", type=float, default=0.01)
    parser.add_argument("--gamma", type=float, default=0.3)
    parser.add_argument("--dyn_cos_weight", type=float, default=0.2)
    parser.add_argument("--edge_balance_power", type=float, default=1.0)
    parser.add_argument("--branch_weight", type=float, default=0.001)
    parser.add_argument("--branch_margin", type=float, default=0.05)

    freeze_group = parser.add_mutually_exclusive_group()
    freeze_group.add_argument(
        "--freeze_bert",
        dest="freeze_bert",
        action="store_true",
    )
    freeze_group.add_argument(
        "--fine_tune_bert",
        dest="freeze_bert",
        action="store_false",
    )
    # Original baseline fine-tunes BERT; override newer YAML freeze_bert=true.
    parser.set_defaults(freeze_bert=False)
    return parser


if __name__ == "__main__":
    arguments = build_parser().parse_args()
    Main(arguments).forward()