"""SITPCL with balanced latent dynamics and a safe graph adapter.

Modes
-----
no_world:
    Exact original SITPCL path and loss:
    CE(observed) + alpha * TargetCL.
gcn_only:
    Original SITPCL objective with a zero-initialized causal graph adapter
    after SSE. No world transition module is constructed.
dyn:
    Original baseline plus latent transition consistency. Decisions still use
    the original observed logits.
multi_dyn:
    Original baseline plus transition consistency over every adjacent pair in
    a dialogue. Losses are averaged inside each dialogue before the batch
    average, so long dialogues do not dominate training. Decisions still use
    the original observed logits.
balanced_multi_dyn:
    The same transitions and observed-state decisions as multi_dyn, with
    inverse-frequency weights for prefix-tree edges. Weights are normalized
    inside each dialogue, preserving equal dialogue contribution.  Passing
    ``--use_gcn`` inserts a zero-initialized bottleneck graph adapter after
    SSE; both the classifier and balanced dynamics branch consume the adapted
    states. At initialization the adapter is an exact identity mapping.
participant_multi_dyn:
    Multi-transition dynamics conditioned on whether the action speaker is a
    new participant or a participant already observed in the current prefix.
balanced_participant_multi_dyn:
    Participant-conditioned dynamics with prefix-edge frequency balancing.
full:
    Original baseline plus transition consistency and future-state decision
    supervision. Decisions use predicted logits for multi-turn dialogues and
    observed logits for single-turn dialogues.

The world branch is constructed from the causal states already produced by the
original encoder, so the original preprocessing and all samples are retained.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import AutoModel

from src.common import map_sequence, target_CL


class Attention(nn.Module):
    def __init__(self, hidden_dim):
        super().__init__()
        self.query_proj = nn.Linear(hidden_dim, hidden_dim)
        self.key_proj = nn.Linear(hidden_dim, hidden_dim)
        self.value_proj = nn.Linear(hidden_dim, hidden_dim)
        self.scale = hidden_dim ** -0.5

    def forward(self, query, keys, values):
        # This is the original baseline implementation.
        if query.dim() == 1:
            query = query.unsqueeze(0)
        q = self.query_proj(query)
        k = self.key_proj(keys)
        v = self.value_proj(values)
        attention_scores = torch.matmul(q, k.transpose(-2, -1)) * self.scale
        attention_weights = torch.softmax(attention_scores, dim=-1)
        output = torch.matmul(attention_weights, v)
        return output.squeeze(0) if output.size(0) == 1 else output


class SSE(nn.Module):
    def __init__(self, hidden_dim=768):
        super().__init__()
        self.linear_intra = nn.Linear(hidden_dim * 2, hidden_dim)
        self.linear_inter = nn.Linear(hidden_dim, hidden_dim)
        self.attention_intra = Attention(hidden_dim)
        self.attention_inter = Attention(hidden_dim)

    def forward(self, utterances, speakers):
        # This is the original baseline implementation.
        device = utterances.device
        speakers = torch.tensor(map_sequence(speakers), device=device)
        states = []
        last_speaker_index = {}

        for index in range(len(speakers)):
            speaker_id = speakers[index].item()
            if speaker_id not in last_speaker_index:
                states.append(utterances[index])
            else:
                previous_index = last_speaker_index[speaker_id]
                intra_query = self.linear_intra(
                    torch.cat(
                        (states[previous_index], utterances[index]),
                        dim=-1,
                    )
                )
                context = utterances[: index + 1]
                intra_state = self.attention_intra(
                    intra_query,
                    context,
                    context,
                )

                inter_query = self.linear_inter(utterances[index])
                inter_keys = torch.stack(
                    [states[j] for j in range(previous_index, index)]
                )
                inter_state = self.attention_inter(
                    inter_query,
                    inter_keys,
                    inter_keys,
                )
                states.append(intra_state + inter_state)

            last_speaker_index[speaker_id] = index

        return torch.stack(states)


class CausalGraphAdapter(nn.Module):
    """Small zero-initialized relational adapter over causal speaker edges.

    The GRU already models adjacent chronological edges and SSE already builds
    the main dialogue state. The adapter therefore adds only a self relation
    and the latest *past* state of the same speaker. It never reads a future
    utterance or another dialogue.

    The final projection is initialized to exactly zero, so the initial output
    is bit-for-bit ``states`` even though the lower graph layers are randomly
    initialized. This is stronger and safer than a sigmoid gate with a small
    but non-zero initial value.
    """

    def __init__(
        self,
        hidden_dim=768,
        graph_dim=128,
        scale=0.05,
        dropout=0.0,
    ):
        super().__init__()
        if int(graph_dim) <= 0:
            raise ValueError("graph_dim must be positive")
        if not 0.0 <= float(scale) <= 1.0:
            raise ValueError("graph adapter scale must be in [0, 1]")

        self.scale = float(scale)
        self.down_projection = nn.Linear(
            hidden_dim, int(graph_dim), bias=False
        )
        self.self_projection = nn.Linear(
            int(graph_dim), int(graph_dim), bias=False
        )
        self.same_speaker_projection = nn.Linear(
            int(graph_dim), int(graph_dim), bias=False
        )
        self.message_norm = nn.LayerNorm(int(graph_dim))
        self.activation = nn.GELU()
        self.dropout = nn.Dropout(float(dropout))
        self.up_projection = nn.Linear(int(graph_dim), hidden_dim)

        # Exact identity at step zero: states + scale * 0 == states.
        nn.init.zeros_(self.up_projection.weight)
        nn.init.zeros_(self.up_projection.bias)

    def forward(self, states, speakers):
        if states.dim() != 2:
            raise ValueError(
                "graph-adapter states must have shape [turns, hidden]"
            )
        if states.size(0) != len(speakers):
            raise ValueError(
                "speaker count does not match the number of dialogue states"
            )
        if states.size(0) == 0:
            return states, states.new_zeros(())

        graph_states = self.down_projection(states)
        enhanced_states = []
        correction_norms = []
        previous_by_speaker = {}

        for index, speaker in enumerate(speakers):
            message = self.self_projection(graph_states[index])
            degree = 1.0

            speaker_key = str(speaker)
            if speaker_key in previous_by_speaker:
                previous_index = previous_by_speaker[speaker_key]
                message = message + self.same_speaker_projection(
                    graph_states[previous_index]
                )
                degree += 1.0

            message = self.dropout(
                self.activation(self.message_norm(message / degree))
            )
            # Tanh makes ``scale`` a true per-dimension correction bound.
            correction = self.scale * torch.tanh(
                self.up_projection(message)
            )
            enhanced_states.append(states[index] + correction)
            correction_norms.append(
                correction.square().mean().sqrt()
            )
            previous_by_speaker[speaker_key] = index

        return (
            torch.stack(enhanced_states),
            torch.stack(correction_norms).mean(),
        )


class SITCL(nn.Module):
    BASELINE_PREFIXES = ("bert.", "gru.", "fc.", "SSE.")
    WORLD_PREFIXES = (
        "action_encoder.",
        "action_norm.",
        "dynamics.",
        "dynamic_gate.",
        "participant_embedding.",
        "participant_norm.",
        "participant_gate.",
    )

    def __init__(self, config):
        super().__init__()
        self.config = config
        self.alpha = float(config.alpha)
        self.ablation = str(getattr(config, "ablation", "full"))
        if self.ablation not in {
            "no_world",
            "gcn_only",
            "dyn",
            "multi_dyn",
            "balanced_multi_dyn",
            "participant_multi_dyn",
            "balanced_participant_multi_dyn",
            "tree_branch_dyn",
            "full",
        }:
            raise ValueError(
                "ablation must be one of: "
                "no_world, gcn_only, dyn, multi_dyn, balanced_multi_dyn, "
                "participant_multi_dyn, balanced_participant_multi_dyn, "
                "tree_branch_dyn, full"
            )

        # ================================================================
        # Original SITPCL modules. Keep their construction order unchanged.
        # ================================================================
        self.bert = AutoModel.from_pretrained(config.bert_dir)
        self.gru = nn.GRU(
            input_size=768,
            hidden_size=int(config.gru_hidden),
            num_layers=int(config.gru_layer),
            batch_first=True,
        )
        self.fc = nn.Linear(int(config.gru_hidden), int(config.num_classes))
        self.criterion = nn.CrossEntropyLoss()
        self.SSE = SSE(hidden_dim=int(config.gru_hidden))

        self.freeze_bert = bool(getattr(config, "freeze_bert", False))
        if self.freeze_bert:
            for parameter in self.bert.parameters():
                parameter.requires_grad = False

        # ================================================================
        # Optional world branch. no_world creates no additional parameters.
        # fork_rng prevents optional-module initialization from changing the
        # RNG state used by baseline dropout and DataLoader shuffling.
        # ================================================================
        requested_gcn = bool(getattr(config, "use_gcn", False))
        if requested_gcn and self.ablation not in {
            "balanced_multi_dyn",
            "gcn_only",
        }:
            raise ValueError(
                "--use_gcn is supported only with "
                "--ablation balanced_multi_dyn (or gcn_only)"
            )
        self.use_gcn = self.ablation == "gcn_only" or requested_gcn
        self.world_enabled = self.ablation not in {"no_world", "gcn_only"}
        self.future_decision_enabled = self.ablation == "full"
        self.participant_conditioned = self.ablation in {
            "participant_multi_dyn",
            "balanced_participant_multi_dyn",
        }
        self.beta = float(getattr(config, "beta", 0.01))
        self.gamma = float(getattr(config, "gamma", 0.3))
        self.dyn_cos_weight = float(
            getattr(config, "dyn_cos_weight", 0.2)
        )
        self.edge_balance_power = float(
            getattr(config, "edge_balance_power", 1.0)
        )
        self.branch_weight = float(getattr(config, "branch_weight", 0.001))
        self.branch_margin = float(getattr(config, "branch_margin", 0.05))
        if not 0.0 <= self.dyn_cos_weight <= 1.0:
            raise ValueError("dyn_cos_weight must be in [0, 1]")
        if self.edge_balance_power < 0.0:
            raise ValueError("edge_balance_power must be non-negative")
        if self.branch_weight < 0.0 or self.branch_margin < 0.0:
            raise ValueError("branch_weight and branch_margin must be non-negative")

        if self.world_enabled:
            hidden_dim = int(config.gru_hidden)
            with torch.random.fork_rng(devices=[]):
                self.action_encoder = nn.Sequential(
                    nn.Linear(768, hidden_dim),
                    nn.GELU(),
                    nn.Linear(hidden_dim, hidden_dim),
                )
                self.action_norm = nn.LayerNorm(hidden_dim)
                self.dynamics = nn.Sequential(
                    nn.Linear(hidden_dim * 2, hidden_dim),
                    nn.GELU(),
                    nn.Linear(hidden_dim, hidden_dim),
                )
                self.dynamic_gate = nn.Linear(hidden_dim * 2, hidden_dim)
                nn.init.constant_(self.dynamic_gate.bias, -2.0)
                if self.participant_conditioned:
                    # 0: returning participant; 1: new participant.
                    self.participant_embedding = nn.Embedding(2, hidden_dim)
                    self.participant_norm = nn.LayerNorm(hidden_dim)
                    self.participant_gate = nn.Linear(
                        hidden_dim * 2, hidden_dim
                    )
                    nn.init.constant_(self.participant_gate.bias, -2.0)

        if self.use_gcn:
            hidden_dim = int(config.gru_hidden)
            gcn_seed = int(getattr(config, "seed", 0)) + 104729
            # Keep GCN initialization independent without perturbing the RNG
            # stream used by the original baseline and world branch.
            with torch.random.fork_rng(devices=[]):
                torch.manual_seed(gcn_seed)
                self.dialogue_gcn = CausalGraphAdapter(
                    hidden_dim=hidden_dim,
                    graph_dim=int(getattr(config, "gcn_hidden", 128)),
                    scale=float(getattr(config, "gcn_scale", 0.05)),
                    dropout=float(getattr(config, "gcn_dropout", 0.0)),
                )

        self.last_loss_components = {}
        self.last_observed_logits = None
        self.last_predicted_logits = None
        self.last_valid_transition_count = 0

        trainable_bert = sum(
            parameter.numel()
            for parameter in self.bert.parameters()
            if parameter.requires_grad
        )
        total_bert = sum(
            parameter.numel() for parameter in self.bert.parameters()
        )
        print(
            "Model mode: "
            f"{self.ablation} | world={self.world_enabled} | "
            f"use_gcn={self.use_gcn} | "
            f"participant_conditioned={self.participant_conditioned} | "
            f"future_decision={self.future_decision_enabled} | "
            f"edge_balance_power={self.edge_balance_power} | "
            f"branch_weight={self.branch_weight} | "
            f"branch_margin={self.branch_margin}"
        )
        print(
            "BERT trainable ratio:",
            trainable_bert / max(1, total_bert),
        )

    def _world_step(self, state, raw_action, participant_ids=None):
        action = self.action_norm(self.action_encoder(raw_action))
        if self.participant_conditioned:
            if participant_ids is None:
                raise ValueError(
                    "participant-conditioned dynamics requires participant_ids"
                )
            participant = self.participant_norm(
                self.participant_embedding(participant_ids)
            )
            strength = torch.sigmoid(
                self.participant_gate(
                    torch.cat((action, participant), dim=-1)
                )
            )
            action = action + strength * participant
        transition_input = torch.cat((state, action), dim=-1)
        delta_state = self.dynamics(transition_input)
        gate = torch.sigmoid(self.dynamic_gate(transition_input))
        return state + gate * delta_state, gate

    def _transition_distance(self, predictions, targets):
        smooth = F.smooth_l1_loss(
            predictions, targets, reduction="none"
        ).mean(dim=-1)
        cosine = 1.0 - F.cosine_similarity(
            predictions, targets, dim=-1
        )
        return smooth + self.dyn_cos_weight * cosine

    def forward(self, **kwargs):
        input_ids = kwargs["input_ids"]
        input_masks = kwargs["input_masks"]
        input_segments = kwargs["input_segments"]
        speakers = kwargs["speakers"]
        labels = kwargs["label"]
        dialogue_indices = kwargs["dia_idx"]
        targets = kwargs["target"]
        edge_frequencies = kwargs.get("edge_frequencies")
        branch_negative_input_ids = kwargs.get("branch_negative_input_ids")
        branch_negative_attention_mask = kwargs.get(
            "branch_negative_attention_mask"
        )
        branch_negative_valid = kwargs.get("branch_negative_valid")
        branch_indices = kwargs.get("branch_idx")

        # ================================================================
        # Exact original BERT input and legacy -2 pooling.
        # ================================================================
        bert_output = self.bert(
            input_ids=input_ids,
            attention_mask=input_masks,
            token_type_ids=input_segments,
        ).last_hidden_state

        branch_action_embeddings = None
        if self.ablation == "tree_branch_dyn" and self.branch_weight > 0.0:
            if any(
                value is None
                for value in (
                    branch_negative_input_ids,
                    branch_negative_attention_mask,
                    branch_negative_valid,
                    branch_indices,
                )
            ):
                raise KeyError(
                    "tree_branch_dyn requires branch tensors from preprocess.py"
                )
            if branch_negative_input_ids.numel() > 0:
                branch_action_embeddings = self.bert(
                    input_ids=branch_negative_input_ids,
                    attention_mask=branch_negative_attention_mask,
                    token_type_ids=torch.zeros_like(
                        branch_negative_input_ids
                    ),
                ).last_hidden_state[:, -2, :]

        dialogue_states = []
        observed_final_states = []
        predicted_final_states = []
        # Each item below belongs to one dialogue and has shape (T_i, H).
        # T_i=1 for dyn/full and T_i=L_i-1 for multi_dyn.
        transition_predictions = []
        transition_targets = []
        transition_gates = []
        transition_frequencies = []
        valid_transition_indices = []
        dialogue_branch_losses = []
        dialogue_true_branch_distances = []
        dialogue_wrong_branch_distances = []
        dialogue_graph_corrections = []
        branch_wins = 0
        branch_pairs = 0

        for dialogue_id, (start, end) in enumerate(dialogue_indices):
            # Keep this line unchanged for strict baseline reproduction.
            utterance_embeddings = bert_output[start:end, -2, :]
            gru_output, _ = self.gru(
                utterance_embeddings.unsqueeze(0)
            )

            sse_states = self.SSE(
                gru_output.squeeze(0),
                speakers[dialogue_id],
            )

            if self.use_gcn:
                states, correction_norm = self.dialogue_gcn(
                    sse_states,
                    speakers[dialogue_id],
                )
                dialogue_graph_corrections.append(correction_norm)
            else:
                states = sse_states

            dialogue_states.append(states)
            observed_final_states.append(states[-1])

            if self.world_enabled and states.size(0) > 1:
                if self.ablation in {
                    "multi_dyn",
                    "balanced_multi_dyn",
                    "participant_multi_dyn",
                    "balanced_participant_multi_dyn",
                    "tree_branch_dyn",
                }:
                    # v_t + a_(t+1) -> v_(t+1), for every adjacent pair.
                    participant_ids = None
                    if self.participant_conditioned:
                        dialogue_speakers = list(speakers[dialogue_id])
                        participant_ids = []
                        for action_index in range(1, states.size(0)):
                            action_speaker = dialogue_speakers[action_index]
                            previously_seen = (
                                action_speaker in dialogue_speakers[:action_index]
                            )
                            participant_ids.append(0 if previously_seen else 1)
                        participant_ids = torch.tensor(
                            participant_ids,
                            dtype=torch.long,
                            device=states.device,
                        )
                    predicted_transitions, gates = self._world_step(
                        states[:-1],
                        utterance_embeddings[1:],
                        participant_ids,
                    )
                    target_transitions = states[1:].detach()
                    if self.ablation in {
                        "balanced_multi_dyn",
                        "balanced_participant_multi_dyn",
                        "tree_branch_dyn",
                    }:
                        if edge_frequencies is None:
                            raise KeyError(
                                "balanced/tree dynamics requires edge_frequencies "
                                "from preprocess.py"
                            )
                        frequencies = edge_frequencies[dialogue_id].to(
                            device=states.device,
                            dtype=states.dtype,
                        )
                        if frequencies.numel() != predicted_transitions.size(0):
                            raise ValueError(
                                "edge frequency count does not match the "
                                "number of adjacent transitions"
                            )
                    else:
                        frequencies = states.new_ones(
                            predicted_transitions.size(0)
                        )

                    if (
                        self.ablation == "tree_branch_dyn"
                        and self.branch_weight > 0.0
                        and branch_action_embeddings is not None
                    ):
                        branch_start, branch_end = branch_indices[dialogue_id]
                        valid = branch_negative_valid[branch_start:branch_end]
                        if valid.numel() != predicted_transitions.size(0):
                            raise ValueError(
                                "branch mask count does not match transitions"
                            )
                        valid_ids = valid.nonzero(as_tuple=False).flatten()
                        if valid_ids.numel() > 0:
                            wrong_actions = branch_action_embeddings[
                                branch_start:branch_end
                            ].index_select(0, valid_ids)
                            wrong_predictions, _ = self._world_step(
                                states[:-1].index_select(0, valid_ids),
                                wrong_actions,
                            )
                            selected_targets = target_transitions.index_select(
                                0, valid_ids
                            )
                            true_distance = self._transition_distance(
                                predicted_transitions.index_select(0, valid_ids),
                                selected_targets,
                            )
                            wrong_distance = self._transition_distance(
                                wrong_predictions, selected_targets
                            )
                            rank_per_edge = F.relu(
                                self.branch_margin
                                + true_distance
                                - wrong_distance
                            )
                            rank_weights = frequencies.index_select(
                                0, valid_ids
                            ).clamp_min(1.0).pow(-self.edge_balance_power)
                            dialogue_branch_losses.append(
                                (rank_weights * rank_per_edge).sum()
                                / rank_weights.sum().clamp_min(1e-8)
                            )
                            dialogue_true_branch_distances.append(
                                true_distance.mean()
                            )
                            dialogue_wrong_branch_distances.append(
                                wrong_distance.mean()
                            )
                            branch_wins += int(
                                (true_distance < wrong_distance).sum().item()
                            )
                            branch_pairs += int(true_distance.numel())
                else:
                    # Preserve the original last-transition experiment.
                    predicted_state, gate = self._world_step(
                        states[-2],
                        utterance_embeddings[-1],
                    )
                    predicted_transitions = predicted_state.unsqueeze(0)
                    target_transitions = states[-1].detach().unsqueeze(0)
                    gates = gate.unsqueeze(0)
                    frequencies = states.new_ones(1)

                predicted_final_states.append(predicted_transitions[-1])
                transition_predictions.append(predicted_transitions)
                transition_targets.append(target_transitions)
                transition_gates.append(gates)
                transition_frequencies.append(frequencies)
                valid_transition_indices.append(dialogue_id)
            else:
                # Single-turn examples remain in CE/TargetCL and evaluation.
                predicted_final_states.append(states[-1])

        observed_states = torch.stack(observed_final_states)
        observed_logits = self.fc(observed_states)

        # ================================================================
        # Exact original baseline objective.
        # ================================================================
        observed_ce = self.criterion(observed_logits, labels)
        target_cl_loss = target_CL(
            dialogue_states,
            targets,
            self.config,
        )
        baseline_loss = observed_ce + self.alpha * target_cl_loss

        zero = observed_logits.new_zeros(())
        graph_correction_mean = (
            torch.stack(dialogue_graph_corrections).mean()
            if dialogue_graph_corrections
            else zero
        )
        dynamics_loss = zero
        smooth_l1_loss = zero
        cosine_loss = zero
        predicted_ce = zero
        gate_mean = zero
        edge_frequency_mean = zero
        edge_balance_weight_mean = zero
        branch_loss = zero
        true_branch_distance = zero
        wrong_branch_distance = zero
        branch_gap = zero
        branch_win_rate = zero
        branch_pair_count = zero
        predicted_logits = observed_logits

        if self.world_enabled:
            predicted_states = torch.stack(predicted_final_states)
            predicted_logits = self.fc(predicted_states)

            if transition_predictions:
                # Average within each dialogue first, then across dialogues.
                # This prevents a long dialogue from receiving more weight
                # simply because it contains more adjacent transitions.
                dialogue_smooth_losses = []
                dialogue_cosine_losses = []
                dialogue_gate_means = []
                dialogue_frequency_means = []
                dialogue_balance_weight_means = []
                for predictions, targets, gates, frequencies in zip(
                    transition_predictions,
                    transition_targets,
                    transition_gates,
                    transition_frequencies,
                ):
                    if (
                        self.ablation in {
                            "balanced_multi_dyn",
                            "balanced_participant_multi_dyn",
                            "tree_branch_dyn",
                        }
                        and self.edge_balance_power > 0.0
                    ):
                        smooth_per_transition = F.smooth_l1_loss(
                            predictions,
                            targets,
                            reduction="none",
                        ).mean(dim=-1)
                        cosine_per_transition = (
                            1.0
                            - F.cosine_similarity(
                                predictions,
                                targets,
                                dim=-1,
                            )
                        )
                        balance_weights = frequencies.clamp_min(1.0).pow(
                            -self.edge_balance_power
                        )
                        weight_sum = balance_weights.sum().clamp_min(1e-8)
                        dialogue_smooth_losses.append(
                            (balance_weights * smooth_per_transition).sum()
                            / weight_sum
                        )
                        dialogue_cosine_losses.append(
                            (balance_weights * cosine_per_transition).sum()
                            / weight_sum
                        )
                    else:
                        balance_weights = torch.ones_like(frequencies)
                        dialogue_smooth_losses.append(
                            F.smooth_l1_loss(predictions, targets)
                        )
                        dialogue_cosine_losses.append(
                            (
                                1.0
                                - F.cosine_similarity(
                                    predictions,
                                    targets,
                                    dim=-1,
                                )
                            ).mean()
                        )
                    dialogue_gate_means.append(gates.mean())
                    dialogue_frequency_means.append(frequencies.mean())
                    dialogue_balance_weight_means.append(
                        balance_weights.mean()
                    )

                smooth_l1_loss = torch.stack(
                    dialogue_smooth_losses
                ).mean()
                cosine_loss = torch.stack(
                    dialogue_cosine_losses
                ).mean()
                dynamics_loss = (
                    smooth_l1_loss
                    + self.dyn_cos_weight * cosine_loss
                )
                gate_mean = torch.stack(dialogue_gate_means).mean()
                edge_frequency_mean = torch.stack(
                    dialogue_frequency_means
                ).mean()
                edge_balance_weight_mean = torch.stack(
                    dialogue_balance_weight_means
                ).mean()

                if self.future_decision_enabled:
                    index_tensor = torch.tensor(
                        valid_transition_indices,
                        device=labels.device,
                        dtype=torch.long,
                    )
                    predicted_ce = self.criterion(
                        predicted_logits.index_select(0, index_tensor),
                        labels.index_select(0, index_tensor),
                    )

            if dialogue_branch_losses:
                branch_loss = torch.stack(dialogue_branch_losses).mean()
                true_branch_distance = torch.stack(
                    dialogue_true_branch_distances
                ).mean()
                wrong_branch_distance = torch.stack(
                    dialogue_wrong_branch_distances
                ).mean()
                branch_gap = wrong_branch_distance - true_branch_distance
                branch_win_rate = observed_logits.new_tensor(
                    branch_wins / max(1, branch_pairs)
                )
                branch_pair_count = observed_logits.new_tensor(
                    float(branch_pairs)
                )

        if self.ablation in {"no_world", "gcn_only"}:
            loss = baseline_loss
            selected_logits = observed_logits
        elif self.ablation in {
            "dyn",
            "multi_dyn",
            "balanced_multi_dyn",
            "participant_multi_dyn",
            "balanced_participant_multi_dyn",
        }:
            loss = baseline_loss + self.beta * dynamics_loss
            selected_logits = observed_logits
        elif self.ablation == "tree_branch_dyn":
            loss = (
                baseline_loss
                + self.beta * dynamics_loss
                + self.branch_weight * branch_loss
            )
            selected_logits = observed_logits
        else:
            loss = (
                baseline_loss
                + self.beta * dynamics_loss
                + self.gamma * predicted_ce
            )
            selected_logits = predicted_logits

        self.last_observed_logits = observed_logits.detach()
        self.last_predicted_logits = predicted_logits.detach()
        self.last_valid_transition_count = sum(
            predictions.size(0)
            for predictions in transition_predictions
        )
        self.last_loss_components = {
            "observed_ce": observed_ce.detach(),
            "target_cl": target_cl_loss.detach(),
            "dynamics": dynamics_loss.detach(),
            "smooth_l1": smooth_l1_loss.detach(),
            "cosine": cosine_loss.detach(),
            "predicted_ce": predicted_ce.detach(),
            "gate_mean": gate_mean.detach(),
            "edge_frequency_mean": edge_frequency_mean.detach(),
            "edge_balance_weight_mean": edge_balance_weight_mean.detach(),
            "branch_loss": branch_loss.detach(),
            "true_branch_distance": true_branch_distance.detach(),
            "wrong_branch_distance": wrong_branch_distance.detach(),
            "branch_gap": branch_gap.detach(),
            "branch_win_rate": branch_win_rate.detach(),
            "branch_pair_count": branch_pair_count.detach(),
            "graph_correction_mean": graph_correction_mean.detach(),
        }
        return loss, selected_logits, labels