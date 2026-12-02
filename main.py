"""PBMD-SITPCL training runner with world-model ablation support.



The three controlled variants below are implemented by ``src.model.SITCL``:



* ``balanced_no_action`` removes action content while preserving dimensions.

* ``balanced_shuffled_action`` breaks state-action alignment during training.

* ``balanced_permuted_frequency`` breaks edge-frequency alignment in training.

* ``balanced_depth_only`` preserves only the depth-specific mean PBSTL weight.



This runner exposes those modes, records their intervention diagnostics, and

keeps the fixed protocol: train for the configured epochs, select on Dev,

reload the Dev-best checkpoint, and evaluate Test once.



The final Test pass also reports two analysis views without running Test a

second time:



* conversation depth: 1, 2, 3, 4, 5, and >=6 turns;

* target type: N (noun-phrase target) and C (claim target).

"""



import argparse

import json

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



DEPTH_BUCKETS = ("1", "2", "3", "4", "5", ">=6")

TARGET_TYPE_BUCKETS = ("N", "C")

REDUNDANCY_BUCKETS = ("No-transition", "Low", "Medium", "High")
FREQUENCY_BUCKETS = ("1", "2-3", "4-7", ">=8")

TRANSITION_OCCURRENCE_COLUMNS = (
    "seed",
    "ablation",
    "split",
    "doc_id",
    "tree_id",
    "edge_id",
    "depth",
    "transition_index",
    "original_frequency",
    "applied_frequency",
    "raw_weight",
    "weight_source",
    "normalized_weight",
    "smooth_l1",
    "cosine_distance",
    "combined_error",
    "gate_mean",
)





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



        # Apart from the corrected default pooling path, explicit CLI defaults

        # preserve the original run settings and override config.yaml values.

        for key, value in vars(args).items():

            if value is not None:

                setattr(config, key, value)



        if (

            config.pooling_mode == "mask"

            and getattr(config, "expected_initial_dev", None) is not None

        ):

            raise ValueError(

                "--expected_initial_dev audits legacy score reproduction and "

                "is only valid with --pooling_mode legacy_minus2. With "

                "--pooling_mode mask, a legacy checkpoint is a warm start, "

                "not an exact reproduction target."

            )



        self.config = config

        run_name = config.time or "default"

        result_root = (

            f"./result/{config.model_type}_{config.ablation}_"

            f"pool-{config.pooling_mode}_{run_name}"

        )

        self.log_dir = os.path.join(result_root, "log")

        self.pred_dir = os.path.join(result_root, "pred")
        # The preprocessor writes structure and supervision audits here.
        config.prefix_analysis_dir = self.pred_dir

        self.save_dir = os.path.join(result_root, "save")

        self.config_dir = os.path.join(result_root, "config")

        for directory in (

            self.log_dir,

            self.pred_dir,

            self.save_dir,

            self.config_dir,

        ):

            os.makedirs(directory, exist_ok=True)



        self.pred_file = os.path.join(self.pred_dir, f"{config.seed}.csv")

        self.depth_metrics_file = os.path.join(

            self.pred_dir,

            f"{config.seed}_depth_metrics.csv",

        )

        self.target_type_metrics_file = os.path.join(

            self.pred_dir,

            f"{config.seed}_target_type_metrics.csv",

        )

        self.best_model_path = os.path.join(

            self.save_dir, f"best_model_seed{config.seed}.pth"

        )

        self._target_type_map_cache = {}

        self._init_logger()



        set_seed(int(config.seed))

        self.config.device = torch.device(

            f"cuda:{config.cuda_index}"

            if torch.cuda.is_available()

            else "cpu"

        )

        self._save_resolved_config(args)

        self.best_epoch = 0

        self.best_dev_f1 = float("-inf")

        self.warm_started = False



    @staticmethod

    def _jsonable(value):

        if value is None or isinstance(value, (str, int, float, bool)):

            return value

        if isinstance(value, np.generic):

            return value.item()

        if isinstance(value, torch.device):

            return str(value)

        if isinstance(value, dict):

            return {

                str(key): Main._jsonable(item)

                for key, item in value.items()

            }

        if isinstance(value, (list, tuple)):

            return [Main._jsonable(item) for item in value]

        if hasattr(value, "to_dict"):

            return Main._jsonable(value.to_dict())

        if hasattr(value, "__dict__"):

            return Main._jsonable(vars(value))

        return str(value)



    def _save_resolved_config(self, args):

        config_values = (

            dict(self.config)

            if isinstance(self.config, dict)

            else vars(self.config)

        )

        payload = {

            "args": self._jsonable(vars(args)),

            "resolved_config": self._jsonable(config_values),

        }

        path = os.path.join(

            self.config_dir,

            f"seed{self.config.seed}.json",

        )

        with open(path, "w", encoding="utf-8") as file:

            json.dump(payload, file, ensure_ascii=False, indent=2, sort_keys=True)

        logging.info("Resolved run configuration saved: %s", path)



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



    @staticmethod

    def _scalar_int(value, field_name):

        if torch.is_tensor(value):

            if value.numel() != 1:

                raise ValueError(f"{field_name} must contain scalar values")

            value = value.detach().cpu().item()

        elif isinstance(value, np.generic):

            value = value.item()

        return int(value)



    @classmethod

    def _dialogue_depths(cls, data, count):

        """Return one utterance-count depth for each dialogue in a batch."""

        if "dia_idx" not in data:

            raise KeyError(

                "dia_idx is required for conversation-depth analysis"

            )



        spans = data["dia_idx"]

        if torch.is_tensor(spans):

            if spans.numel() != count * 2:

                raise ValueError(

                    "dia_idx tensor must contain exactly two endpoints "

                    "per dialogue"

                )

            spans = spans.detach().cpu().reshape(count, 2).tolist()

        elif isinstance(spans, np.ndarray):

            if spans.size != count * 2:

                raise ValueError(

                    "dia_idx array must contain exactly two endpoints "

                    "per dialogue"

                )

            spans = spans.reshape(count, 2).tolist()



        depths = []

        for span in spans:

            if torch.is_tensor(span):

                span = span.detach().cpu().reshape(-1).tolist()

            elif isinstance(span, np.ndarray):

                span = span.reshape(-1).tolist()

            if not isinstance(span, (list, tuple)) or len(span) != 2:

                raise ValueError(

                    "Each dia_idx entry must be a (start, end) pair"

                )

            start = cls._scalar_int(span[0], "dia_idx start")

            end = cls._scalar_int(span[1], "dia_idx end")

            depth = end - start

            if depth < 1:

                raise ValueError(

                    f"Invalid dialogue span: start={start}, end={end}"

                )

            depths.append(depth)



        if len(depths) != count:

            raise ValueError(

                f"Depth count {len(depths)} does not match label count "

                f"{count}"

            )



        # The current preprocessing keeps one speaker id per utterance. This

        # independent check catches accidental changes to dia_idx construction.

        speakers = data.get("speakers")

        if isinstance(speakers, (list, tuple)) and len(speakers) == count:

            speaker_depths = []

            for dialogue_speakers in speakers:

                if torch.is_tensor(dialogue_speakers):

                    speaker_depths.append(int(dialogue_speakers.numel()))

                else:

                    speaker_depths.append(len(dialogue_speakers))

            if speaker_depths != depths:

                raise ValueError(

                    "dia_idx depths do not match speaker-sequence lengths: "

                    f"{depths} vs {speaker_depths}"

                )

        return depths



    @staticmethod

    def _depth_bucket(depth):

        depth = int(depth)

        return str(depth) if depth <= 5 else ">=6"



    @staticmethod

    def _doc_id_key(value):

        if torch.is_tensor(value):

            if value.numel() != 1:

                raise ValueError("doc_id tensors must be scalar")

            value = value.detach().cpu().item()

        elif isinstance(value, np.generic):

            value = value.item()

        return str(value)



    @staticmethod

    def _normalize_target_type(value):

        if torch.is_tensor(value):

            if value.numel() != 1:

                raise ValueError("target_type tensors must be scalar")

            value = value.detach().cpu().item()

        elif isinstance(value, np.generic):

            value = value.item()

        if isinstance(value, bytes):

            value = value.decode("utf-8")



        normalized = str(value).strip().lower().replace("-", "_")

        noun_aliases = {

            "n",

            "0",

            "noun",

            "noun_phrase",

            "noun phrase",

            "np",

        }

        claim_aliases = {"c", "1", "claim", "claim_target"}

        if normalized in noun_aliases:

            return "N"

        if normalized in claim_aliases:

            return "C"

        raise ValueError(

            "Unknown target_type value "

            f"{value!r}; expected n/N (noun phrase) or c/C (claim)"

        )



    def _target_type_map(self, mode):

        """Load the explicit target_type field from the split JSON."""

        if mode in self._target_type_map_cache:

            return self._target_type_map_cache[mode]



        path = getattr(self.config, f"{mode}_path", None)

        if not path:

            raise KeyError(

                f"config.{mode}_path is required for target-type analysis"

            )

        with open(path, "r", encoding="utf-8") as file:

            records = json.load(file)

        if not isinstance(records, list):

            raise TypeError(f"{path} must contain a JSON list")



        mapping = {}

        for index, record in enumerate(records):

            if "id" not in record or "target_type" not in record:

                raise KeyError(

                    f"Record {index} in {path} must contain id and "

                    "target_type"

                )

            key = self._doc_id_key(record["id"])

            value = self._normalize_target_type(record["target_type"])

            if key in mapping and mapping[key] != value:

                raise ValueError(

                    f"Conflicting target types for doc_id={record['id']!r}"

                )

            mapping[key] = value

        self._target_type_map_cache[mode] = mapping

        return mapping



    def _target_types(self, data, mode, doc_ids):

        """Get N/C per sample, preferring a future explicit batch field."""

        if "target_type" in data:

            values = data["target_type"]

            if torch.is_tensor(values):

                values = values.detach().cpu().reshape(-1).tolist()

            elif isinstance(values, np.ndarray):

                values = values.reshape(-1).tolist()

            elif not isinstance(values, (list, tuple)):

                values = [values]

            values = [self._normalize_target_type(value) for value in values]

            if len(values) != len(doc_ids):

                raise ValueError(

                    "target_type count does not match the number of samples"

                )

            return values



        mapping = self._target_type_map(mode)

        result = []

        for doc_id in doc_ids:

            key = self._doc_id_key(doc_id)

            if key not in mapping:

                raise KeyError(

                    f"doc_id={doc_id!r} is absent from {mode}_path; cannot "

                    "recover target_type"

                )

            result.append(mapping[key])

        return result



    @classmethod

    def _metrics_by_group(cls, trues, predictions, groups, order):

        if not (len(trues) == len(predictions) == len(groups)):

            raise ValueError(

                "true labels, predictions, and analysis groups must have "

                "identical lengths"

            )



        result = {}

        for group_name in order:

            indices = [

                index

                for index, value in enumerate(groups)

                if value == group_name

            ]

            if not indices:

                continue

            group_trues = [trues[index] for index in indices]

            group_predictions = [predictions[index] for index in indices]

            supports = np.bincount(

                np.asarray(group_trues, dtype=np.int64),

                minlength=3,

            )[:3]

            result[group_name] = {

                "n": len(indices),

                "support_favor": int(supports[0]),

                "support_against": int(supports[1]),

                "support_none": int(supports[2]),

                **cls.get_metrics(group_trues, group_predictions),

            }

        return result



    def _write_group_metrics(self, path, group_column, metrics, order):

        rows = []

        for group_name in order:

            if group_name not in metrics:

                continue

            values = metrics[group_name]

            rows.append(

                {

                    "seed": int(self.config.seed),

                    "ablation": self.config.ablation,

                    "pooling_mode": self.config.pooling_mode,

                    group_column: group_name,

                    "n": values["n"],

                    "support_favor": values["support_favor"],

                    "support_against": values["support_against"],

                    "support_none": values["support_none"],

                    "macro_f1": 100.0 * values["macro_f1"],

                    "favor_f1": 100.0 * values["favor"],

                    "against_f1": 100.0 * values["against"],

                    "none_f1": 100.0 * values["neutral"],

                    "f_avg": 100.0 * values["f_avg"],

                    "accuracy": 100.0 * values["accuracy"],

                }

            )

        pd.DataFrame(rows).to_csv(path, index=False)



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

        depths = []

        target_types = []
        prefix_scores = []
        tree_ids = []
        collect_this_pass = bool(getattr(self.config, "run_prefix_diagnostics", False)) and mode == "test" and str(getattr(self.config, "prefix_diag_split", "train")) == "test"
        old_collect_flag = bool(getattr(self.model, "collect_transition_diagnostics", False))
        if collect_this_pass:
            self.model.collect_transition_diagnostics = True
        collected_transition_rows = []



        with torch.no_grad():

            for data in tqdm(data_loader, desc=mode):

                data = move_to_device(data, self.config.device)

                loss, selected_logits, labels = self.model(**data)
                if collect_this_pass:
                    collected_transition_rows.extend(getattr(self.model, "last_transition_diagnostics", []))

                total_loss += float(loss.item())



                labels_cpu = labels.reshape(-1).detach().cpu()

                selected = selected_logits.argmax(dim=-1).detach().cpu()

                observed = (

                    self.model.last_observed_logits.argmax(dim=-1).cpu()

                )

                predicted = (

                    self.model.last_predicted_logits.argmax(dim=-1).cpu()

                )



                batch_doc_ids = self._doc_ids(

                    data,

                    labels_cpu.numel(),

                    len(doc_ids),

                )

                if len(batch_doc_ids) != labels_cpu.numel():

                    raise ValueError(

                        "doc_id count does not match the number of labels"

                    )

                batch_depths = self._dialogue_depths(

                    data,

                    labels_cpu.numel(),

                )

                batch_target_types = self._target_types(

                    data,

                    mode,

                    batch_doc_ids,

                )



                trues.extend(labels_cpu.tolist())

                selected_predictions.extend(selected.tolist())

                observed_predictions.extend(observed.tolist())

                predicted_predictions.extend(predicted.tolist())

                doc_ids.extend(batch_doc_ids)

                depths.extend(batch_depths)

                target_types.extend(batch_target_types)
                values = data.get("prefix_redundancy", [])
                if torch.is_tensor(values):
                    values = values.detach().cpu().reshape(-1).tolist()
                prefix_scores.extend([float(value) for value in values])
                tree_ids.extend(list(data.get("tree_id", [""] * len(batch_doc_ids))))

        if collect_this_pass:
            self.model.collect_transition_diagnostics = old_collect_flag
            self._pending_transition_diagnostics = collected_transition_rows



        depth_groups = [self._depth_bucket(depth) for depth in depths]

        by_depth = self._metrics_by_group(

            trues,

            selected_predictions,

            depth_groups,

            DEPTH_BUCKETS,

        )

        by_target_type = self._metrics_by_group(

            trues,

            selected_predictions,

            target_types,

            TARGET_TYPE_BUCKETS,

        )



        result = {

            "loss": total_loss / max(1, len(data_loader)),

            "selected": self.get_metrics(trues, selected_predictions),

            "observed": self.get_metrics(trues, observed_predictions),

            "predicted": self.get_metrics(trues, predicted_predictions),

            "by_depth": by_depth,

            "by_target_type": by_target_type,

        }



        if write_predictions:

            pd.DataFrame(

                {

                    "doc_id": doc_ids,

                    "conversation_depth": depths,

                    "depth_group": depth_groups,

                    "target_type": target_types,

                    "true": trues,

                    "pred": selected_predictions,

                    "pred_observed": observed_predictions,

                    "pred_predicted": predicted_predictions,
                    "tree_id": tree_ids,
                    "prefix_redundancy_score": prefix_scores,

                }

            ).to_csv(self.pred_file, index=False)

            if prefix_scores:
                multi_turn = [score for score, depth in zip(prefix_scores, depths) if depth > 1]
                cuts = np.quantile(multi_turn, [1 / 3, 2 / 3]) if multi_turn else [0.0, 0.0]
                redundancy_groups = []
                for score, depth in zip(prefix_scores, depths):
                    if depth <= 1:
                        redundancy_groups.append("No-transition")
                    elif score <= cuts[0]:
                        redundancy_groups.append("Low")
                    elif score <= cuts[1]:
                        redundancy_groups.append("Medium")
                    else:
                        redundancy_groups.append("High")
                depth_matched_groups = ["No-transition"] * len(prefix_scores)
                for depth in sorted(set(depths)):
                    if depth <= 1:
                        continue
                    indices = [index for index, value in enumerate(depths) if value == depth]
                    depth_scores = [prefix_scores[index] for index in indices]
                    depth_cuts = np.quantile(depth_scores, [1 / 3, 2 / 3])
                    for index in indices:
                        score = prefix_scores[index]
                        if score <= depth_cuts[0]:
                            depth_matched_groups[index] = "Low"
                        elif score <= depth_cuts[1]:
                            depth_matched_groups[index] = "Medium"
                        else:
                            depth_matched_groups[index] = "High"
                prediction_frame = pd.read_csv(self.pred_file)
                prediction_frame["redundancy_group"] = redundancy_groups
                prediction_frame["depth_matched_redundancy_group"] = depth_matched_groups
                prediction_frame.to_csv(self.pred_file, index=False)
                redundancy_rows = []
                group_order = ("Low", "Medium", "High", "No-transition")
                for scheme, groups in (("global_tertile", redundancy_groups), ("within_depth_tertile", depth_matched_groups)):
                    scheme_metrics = self._metrics_by_group(trues, selected_predictions, groups, group_order)
                    for group_name, values in scheme_metrics.items():
                        redundancy_rows.append({"seed": int(self.config.seed), "ablation": self.config.ablation, "scheme": scheme, "redundancy_group": group_name, "n": values["n"], "support_favor": values["support_favor"], "support_against": values["support_against"], "support_none": values["support_none"], "favor_f1": 100.0 * values["favor"], "against_f1": 100.0 * values["against"], "none_f1": 100.0 * values["neutral"], "macro_f1": 100.0 * values["macro_f1"], "accuracy": 100.0 * values["accuracy"]})
                pd.DataFrame(redundancy_rows).to_csv(os.path.join(self.pred_dir, f"{self.config.seed}_prefix_redundancy_metrics.csv"), index=False)
                depth_rows = []
                for depth in sorted(set(depths)):
                    for group_name in group_order:
                        indices = [index for index, (sample_depth, group) in enumerate(zip(depths, depth_matched_groups)) if sample_depth == depth and group == group_name]
                        if not indices:
                            continue
                        group_true = [trues[index] for index in indices]
                        group_pred = [selected_predictions[index] for index in indices]
                        values = self.get_metrics(group_true, group_pred)
                        support = np.bincount(np.asarray(group_true, dtype=np.int64), minlength=3)[:3]
                        depth_rows.append({"seed": int(self.config.seed), "ablation": self.config.ablation, "conversation_depth": depth, "redundancy_group": group_name, "n": len(indices), "support_favor": int(support[0]), "support_against": int(support[1]), "support_none": int(support[2]), "favor_f1": 100.0 * values["favor"], "against_f1": 100.0 * values["against"], "none_f1": 100.0 * values["neutral"], "macro_f1": 100.0 * values["macro_f1"], "accuracy": 100.0 * values["accuracy"]})
                pd.DataFrame(depth_rows).to_csv(os.path.join(self.pred_dir, f"{self.config.seed}_depth_redundancy_metrics.csv"), index=False)

            self._write_group_metrics(

                self.depth_metrics_file,

                "depth",

                by_depth,

                DEPTH_BUCKETS,

            )

            self._write_group_metrics(

                self.target_type_metrics_file,

                "target_type",

                by_target_type,

                TARGET_TYPE_BUCKETS,

            )

        return result



    @staticmethod

    def _log_group_metrics(prefix, group_field, metrics, order):

        for group_name in order:

            if group_name not in metrics:

                continue

            values = metrics[group_name]

            logging.info(

                "FINAL TEST %s | %s=%s | N=%d | Macro-F1=%.2f | "

                "Favor=%.2f | Against=%.2f | None=%.2f | "

                "F_avg=%.2f | Acc=%.2f | Support(F/A/N)=%d/%d/%d",

                prefix,

                group_field,

                group_name,

                values["n"],

                100 * values["macro_f1"],

                100 * values["favor"],

                100 * values["against"],

                100 * values["neutral"],

                100 * values["f_avg"],

                100 * values["accuracy"],

                values["support_favor"],

                values["support_against"],

                values["support_none"],

            )



    def _log_final_test(self, test, best_epoch):

        selected = test["selected"]

        logging.info(

            "FINAL TEST | ablation=%s | best epoch=%s | loss=%.4f | "

            "Macro-F1=%.2f | Favor=%.2f | Against=%.2f | None=%.2f | "

            "F_avg=%.2f | Acc=%.2f | Obs-F1=%.2f | Pred-F1=%.2f",

            self.config.ablation,

            str(best_epoch),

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

        self._log_group_metrics(

            "DEPTH",

            "depth",

            test["by_depth"],

            DEPTH_BUCKETS,

        )

        self._log_group_metrics(

            "TARGET TYPE",

            "target_type",

            test["by_target_type"],

            TARGET_TYPE_BUCKETS,

        )

        logging.info(

            "Analysis files | predictions=%s | depth=%s | target_type=%s",

            self.pred_file,

            self.depth_metrics_file,

            self.target_type_metrics_file,

        )



    def _run_transition_diagnostics(self, precollected_rows=None):
        """Collect per-transition errors on train/dev after checkpoint selection."""
        if not bool(getattr(self.config, "run_prefix_diagnostics", False)):
            return
        split = str(getattr(self.config, "prefix_diag_split", "train"))
        if precollected_rows is not None:
            rows = list(precollected_rows)
        else:
            if split == "test":
                logging.warning("Prefix diagnostics on test require collection during the official Test pass")
                return
            loader = self.trainLoader if split == "train" else self.devLoader
            rows = []
            old_flag = bool(getattr(self.model, "collect_transition_diagnostics", False))
            old_training = self.model.training
            self.model.collect_transition_diagnostics = True
            self.model.eval()
            with torch.no_grad():
                for data in tqdm(loader, desc=f"prefix-diagnostics-{split}"):
                    data = move_to_device(data, self.config.device)
                    self.model(**data)
                    rows.extend(getattr(self.model, "last_transition_diagnostics", []))
            self.model.collect_transition_diagnostics = old_flag
            self.model.train(old_training)
        columns = ["doc_id", "tree_id", "edge_id", "depth", "transition_index", "original_frequency", "applied_frequency", "raw_weight", "weight_source", "normalized_weight", "smooth_l1", "cosine_distance", "combined_error", "gate_mean"]
        occurrence_path = os.path.join(self.pred_dir, f"{self.config.seed}_{split}_transition_occurrences.csv")
        pd.DataFrame(rows, columns=columns).to_csv(occurrence_path, index=False)
        if not rows:
            pd.DataFrame([{"status": "no dynamic transitions collected", "ablation": self.config.ablation}]).to_csv(os.path.join(self.pred_dir, f"{self.config.seed}_{split}_frequency_bucket_metrics.csv"), index=False)
            return
        frame = pd.DataFrame(rows)
        edge_frame = frame.groupby("edge_id", as_index=False).agg(tree_id=("tree_id", "first"), depth=("depth", "first"), frequency=("original_frequency", "first"), occurrences=("edge_id", "size"), normalized_weight=("normalized_weight", "mean"), smooth_l1=("smooth_l1", "mean"), cosine_distance=("cosine_distance", "mean"), combined_error=("combined_error", "mean"), gate_mean=("gate_mean", "mean"))
        edge_frame.to_csv(os.path.join(self.pred_dir, f"{self.config.seed}_{split}_transition_edges.csv"), index=False)
        def bucket(value):
            value = float(value)
            return "1" if value <= 1 else "2-3" if value <= 3 else "4-7" if value <= 7 else ">=8"
        bucket_rows = []
        edge_frame["frequency_bucket"] = edge_frame["frequency"].map(bucket)
        for name, group in edge_frame.groupby("frequency_bucket", sort=False):
            result = {"frequency_bucket": name, "unique_edges": len(group), "occurrences": int(group["occurrences"].sum())}
            for metric in ("smooth_l1", "cosine_distance", "combined_error", "gate_mean", "normalized_weight"):
                result[f"{metric}_mean"] = float(group[metric].mean())
                result[f"{metric}_std"] = float(group[metric].std(ddof=0))
            bucket_rows.append(result)
        pd.DataFrame(bucket_rows).to_csv(os.path.join(self.pred_dir, f"{self.config.seed}_{split}_frequency_bucket_metrics.csv"), index=False)
        masses = edge_frame["normalized_weight"].to_numpy(dtype=float)
        top = edge_frame.sort_values("frequency", ascending=False).head(max(1, int(np.ceil(len(edge_frame) * .1))))
        pd.DataFrame([{"ablation": self.config.ablation, "split": split, "unique_edges": len(edge_frame), "mass_sum": float(masses.sum()), "effective_edges": float(1.0 / max(1e-12, (masses * masses).sum())), "top10_frequency_edge_mass": float(top["normalized_weight"].sum())}]).to_csv(os.path.join(self.pred_dir, f"{self.config.seed}_{split}_observed_supervision_audit.csv"), index=False)
        logging.info("Transition diagnostics saved: %s", occurrence_path)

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

        if self.config.pooling_mode == "mask":

            logging.warning(

                "Warm-starting a legacy checkpoint with pooling_mode=mask "

                "only reuses its weights; it does not reproduce the legacy "

                "pooling scores. Use pooling_mode=legacy_minus2 for an exact "

                "legacy-score reproduction audit."

            )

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



    def load_evaluation_checkpoint(self):

        """Load an already selected Dev-best checkpoint for Test-only analysis."""

        path = str(getattr(self.config, "eval_checkpoint", "") or "")

        if not path:

            return False

        if os.path.isdir(path):

            raise IsADirectoryError(

                "--eval_checkpoint must point to a .pth file, not a "

                f"directory: {path}"

            )

        if not os.path.isfile(path):

            raise FileNotFoundError(path)



        state = load_state_dict_compat(

            path,

            self.config.device,

            expected_keys=self.model.state_dict().keys(),

        )

        incompatible = self.model.load_state_dict(state, strict=False)

        missing = [

            key

            for key in incompatible.missing_keys

            if not is_optional_bert_buffer(key)

        ]

        unexpected = [

            key

            for key in incompatible.unexpected_keys

            if not is_optional_bert_buffer(key)

        ]

        if missing or unexpected:

            raise RuntimeError(

                "Evaluation checkpoint does not exactly match the requested "

                f"model configuration. Missing keys: {missing}; "

                f"unexpected keys: {unexpected}. Check --ablation, "

                "--pooling_mode, --no_gcn/--use_gcn, and model.py."

            )

        logging.info("Loaded Test-only evaluation checkpoint: %s", path)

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

            "pooling_mode=%s | "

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

            self.config.pooling_mode,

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

            f"shuffled_edges/batch="

            f"{components.get('shuffled_action_count', 0.0):.2f} | "

            f"shuffle_single_fallback/batch="

            f"{components.get('shuffled_action_single_fallback', 0.0):.2f} | "

            f"permuted_freq_dialogues/batch="

            f"{components.get('permuted_frequency_dialogues', 0.0):.2f} | "

            f"permuted_freq_edges/batch="

            f"{components.get('permuted_frequency_edges', 0.0):.2f} | "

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

        self._log_final_test(test, self.best_epoch)
        self._run_transition_diagnostics(getattr(self, "_pending_transition_diagnostics", None))



    def forward(self):

        self.trainLoader, self.devLoader, self.testLoader = DataProcessor(

            self.config

        ).get_data()

        if bool(getattr(self.config, "structure_audit_only", False)):
            logging.info("Structure/supervision audit completed; model training was skipped")
            return

        self.model = SITCL(self.config).to(self.config.device)



        if str(getattr(self.config, "eval_checkpoint", "") or ""):

            if str(getattr(self.config, "init_checkpoint", "") or ""):

                raise ValueError(

                    "--eval_checkpoint and --init_checkpoint cannot be used "

                    "together"

                )

            self.load_evaluation_checkpoint()

            logging.info(

                "Test-only analysis: training and Dev selection are skipped"

            )

            test = self.evaluate_iter("test", write_predictions=True)

            self._log_final_test(test, "loaded-checkpoint")
            self._run_transition_diagnostics(getattr(self, "_pending_transition_diagnostics", None))

            logging.info("End Test-only analysis")

            return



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

    # Original numeric training defaults; pooling defaults to the corrected path.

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

        "--pooling_mode",

        choices=("mask", "legacy_minus2"),

        default="mask",

        help=(

            "Utterance-vector extraction mode. 'mask' uses the actual template "

            "MASK position; 'legacy_minus2' preserves the old fixed-index path."

        ),

    )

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

        "--eval_checkpoint",

        type=str,

        default="",

        help=(

            "Optional Dev-best .pth checkpoint for Test-only depth and "

            "target-type analysis. When set, training and Dev selection are "

            "skipped; --ablation and all architecture flags must match the "

            "checkpoint."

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

            "balanced_no_action",

            "balanced_shuffled_action",

            "balanced_permuted_frequency",
            "balanced_depth_matched_permutation",

            "balanced_depth_only",

            "participant_multi_dyn",

            "balanced_participant_multi_dyn",

            "tree_branch_dyn",

            "full",

        ),

        default="balanced_multi_dyn",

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
    parser.add_argument("--frequency_permutation_seed", type=int, default=2026)
    parser.add_argument(
        "--run_prefix_diagnostics",
        action="store_true",
        help="Collect per-transition prediction errors after checkpoint selection.",
    )
    parser.add_argument(
        "--structure_audit_only",
        action="store_true",
        help="Write prefix structure and analytical supervision audits, then exit before model construction.",
    )
    parser.add_argument(
        "--prefix_diag_split",
        choices=("train", "dev", "test"),
        default="train",
        help="Split for optional per-transition diagnostics.",
    )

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
