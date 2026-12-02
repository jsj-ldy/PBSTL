from collections import Counter
import json

from transformers import AutoTokenizer
from tqdm import tqdm
from torch.utils.data import DataLoader, Dataset
import torch

class MyDataset(Dataset):
    def __init__(self, data):
        self.data = data
    def __len__(self):
        return len(self.data)
    def __getitem__(self, index):
        return self.data[index]
    
class DataProcessor():
    def __init__(self, config):
        self.tokenizer = AutoTokenizer.from_pretrained(config.bert_dir)
        self.config = config

    @staticmethod
    def _edge_key(dialogue, child_index):
        """Return a stable key for one prefix-tree edge.

        The child prefix uniquely identifies its direct parent edge. Prefer the
        original path ``index`` when it is available; the current processed
        files do not retain it, so target + text prefix + speaker prefix is the
        deterministic fallback.
        """
        path = dialogue.get("index")
        sentences = dialogue["sentences"]
        speakers = dialogue["speakers"]
        target = str(dialogue["target"])

        if isinstance(path, (list, tuple)) and len(path) == len(sentences):
            return (
                "path",
                target,
                tuple(str(node_id) for node_id in path[: child_index + 1]),
            )

        return (
            "text",
            target,
            tuple(str(text) for text in sentences[: child_index + 1]),
            tuple(str(speaker) for speaker in speakers[: child_index + 1]),
        )

    @staticmethod
    def _parent_key(dialogue, child_index):
        """Stable identity of the parent prefix before ``child_index``."""
        path = dialogue.get("index")
        sentences = dialogue["sentences"]
        speakers = dialogue["speakers"]
        target = str(dialogue["target"])
        if isinstance(path, (list, tuple)) and len(path) == len(sentences):
            return (
                "path",
                target,
                tuple(str(node_id) for node_id in path[:child_index]),
            )
        return (
            "text",
            target,
            tuple(str(text) for text in sentences[:child_index]),
            tuple(str(speaker) for speaker in speakers[:child_index]),
        )

    @classmethod
    def _attach_edge_frequencies(cls, dialogues, mode):
        """Attach edge frequencies and a deterministic sibling-branch action."""
        edge_counts = Counter()
        outgoing = {}
        for dialogue in dialogues:
            for child_index in range(1, len(dialogue["sentences"])):
                edge_key = cls._edge_key(dialogue, child_index)
                parent_key = cls._parent_key(dialogue, child_index)
                edge_counts[edge_key] += 1
                candidate = {
                    "edge_key": edge_key,
                    "sentence": str(dialogue["sentences"][child_index]),
                    "speaker": dialogue["speakers"][child_index],
                }
                bucket = outgoing.setdefault(parent_key, {})
                bucket.setdefault(edge_key, candidate)

        transition_instances = sum(edge_counts.values())
        unique_edges = len(edge_counts)
        max_repeat = max(edge_counts.values(), default=0)
        mean_repeat = transition_instances / max(1, unique_edges)

        eligible_branches = 0
        branching_parents = sum(len(children) > 1 for children in outgoing.values())
        for dialogue in dialogues:
            dialogue["edge_frequencies"] = [
                float(edge_counts[cls._edge_key(dialogue, child_index)])
                for child_index in range(1, len(dialogue["sentences"]))
            ]
            dialogue["branch_negative_actions"] = []
            for child_index in range(1, len(dialogue["sentences"])):
                edge_key = cls._edge_key(dialogue, child_index)
                parent_key = cls._parent_key(dialogue, child_index)
                siblings = [
                    candidate
                    for candidate_key, candidate in sorted(
                        outgoing[parent_key].items(), key=lambda item: repr(item[0])
                    )
                    if candidate_key != edge_key
                ]
                if siblings:
                    sibling = siblings[0]
                    dialogue["branch_negative_actions"].append(
                        {
                            "sentence": sibling["sentence"],
                            "speaker": sibling["speaker"],
                            "valid": True,
                        }
                    )
                    eligible_branches += 1
                else:
                    dialogue["branch_negative_actions"].append(
                        {"sentence": "", "speaker": 0, "valid": False}
                    )

        print(
            "Tree edge stats | "
            f"split={mode} | instances={transition_instances} | "
            f"unique={unique_edges} | mean_repeat={mean_repeat:.4f} | "
            f"max_repeat={max_repeat} | branching_parents={branching_parents} | "
            f"branch_pairs={eligible_branches} | "
            f"branch_coverage={eligible_branches / max(1, transition_instances):.4f}"
        )
    
    def read_data(self, mode):
        if mode == 'train':
            file_path = self.config.train_path
        elif mode == 'dev':
            file_path = self.config.dev_path
        elif mode == 'test':
            file_path = self.config.test_path
        content = json.load(open(file_path, 'r', encoding='utf-8'))
        self._attach_edge_frequencies(content, mode)
        res = []
        for line in tqdm(content, desc='Processing dialogues for {}'.format(mode)):
            new_dialog = self.parse_dialogue(line, mode)
            res.append(new_dialog)
        return res
    
    def parse_dialogue(self, dialogue, mode):
        new_sentences = []
        new_label_sen = []
        target_indices = []
        target = dialogue["target"]
        speakers = dialogue["speakers"]
        branch_negative_sentences = []
        branch_negative_masks = []
        for negative in dialogue["branch_negative_actions"]:
            if negative["valid"]:
                negative_text = (
                    f'[CLS]在话语“{negative["sentence"]}”中，'
                    f'用户{negative["speaker"]}对[SEP]{target}[SEP]'
                    f'的立场为[MASK][SEP]'
                )
                branch_negative_sentences.append(
                    self.tokenizer.tokenize(negative_text)
                )
                branch_negative_masks.append(1)
            else:
                branch_negative_sentences.append(["[CLS]", "[SEP]"])
                branch_negative_masks.append(0)
        for id, sen in enumerate(dialogue['sentences']):
            new_sen = f'[CLS]在话语“{sen}”中，用户{speakers[id]}对[SEP]{target}[SEP]的立场为[MASK][SEP]'
            if id == len(dialogue['sentences']) - 1:
                label_sen = f'[CLS]在话语“{sen}”中，用户{speakers[id]}对[SEP]{target}[SEP]的立场为{dialogue["label"]}[SEP]'
                label_sen_token = self.tokenizer.tokenize(label_sen)
                new_label_sen.append(label_sen_token)
            tokens = self.tokenizer.tokenize(new_sen)
            new_sentences.append(tokens)
            sep_indices = [i for i, token in enumerate(tokens) if token == '[SEP]']
            target_indices.append([sep_indices[0] + 1, sep_indices[1]])
        dialogue['sentences'] = new_sentences
        dialogue['label_sen'] = new_label_sen
        dialogue['target_idx'] = target_indices
        dialogue["branch_negative_sentences"] = branch_negative_sentences
        dialogue["branch_negative_masks"] = branch_negative_masks
        return dialogue
    
    def transform2indices(self, data):
        res = []
        for document in data:
            (
                sentences,
                speakers,
                label,
                target_idx,
                target,
                label_sen,
                doc_id,
                edge_frequencies,
                branch_negative_sentences,
                branch_negative_masks,
            ) = [
                document[key]
                for key in (
                    "sentences",
                    "speakers",
                    "label",
                    "target_idx",
                    "target",
                    "label_sen",
                    "id",
                    "edge_frequencies",
                    "branch_negative_sentences",
                    "branch_negative_masks",
                )
            ]
            input_ids = list(map(self.tokenizer.convert_tokens_to_ids, sentences))
            input_masks = [[1] * len(w) for w in input_ids]
            input_segments = [[0] * len(w) for w in input_ids]
            input_ids_label = list(map(self.tokenizer.convert_tokens_to_ids, label_sen))
            input_masks_label = [[1] * len(w) for w in input_ids_label]
            input_segments_label = [[0] * len(w) for w in input_ids_label]
            branch_negative_ids = list(
                map(
                    self.tokenizer.convert_tokens_to_ids,
                    branch_negative_sentences,
                )
            )
            res.append(
                (
                    input_ids,
                    input_masks,
                    input_segments,
                    speakers,
                    label,
                    target_idx,
                    target,
                    input_ids_label,
                    input_masks_label,
                    input_segments_label,
                    doc_id,
                    edge_frequencies,
                    branch_negative_ids,
                    branch_negative_masks,
                )
            )
        return res
    
    def forward(self, mode):
        data = self.read_data(mode)
        res = self.transform2indices(data)
        return res
    
    def collate_fn_new(self, batch):
        (
            input_ids,
            input_masks,
            input_segments,
            speakers,
            label,
            target_idx,
            target,
            input_ids_label,
            input_masks_label,
            input_segments_label,
            doc_id,
            edge_frequencies,
            branch_negative_ids,
            branch_negative_masks,
        ) = zip(*batch)
        dialogue_length = list(map(len, input_ids))
        st = 0
        dia_idx = []
        for num in dialogue_length:
            dia_idx.append([st, st + num])
            st += num
        max_lens = max(len(w) for sublist in input_ids for w in sublist)
        padding = lambda input_batch: [w + [0] * (max_lens - len(w)) for sublist in input_batch for w in sublist]
        input_ids, input_masks, input_segments = map(padding, [input_ids, input_masks, input_segments])
        max_lens_label = max(len(w) for sublist in input_ids_label for w in sublist)
        padding_label = lambda input_batch: [w + [0] * (max_lens_label - len(w)) for sublist in input_batch for w in sublist]
        input_ids_label, input_masks_label, input_segments_label = map(padding_label, [input_ids_label, input_masks_label, input_segments_label]) 
        flat_branch_ids = [
            ids for dialogue_ids in branch_negative_ids for ids in dialogue_ids
        ]
        max_branch_len = max((len(ids) for ids in flat_branch_ids), default=2)
        padded_branch_ids = [
            ids + [0] * (max_branch_len - len(ids)) for ids in flat_branch_ids
        ]
        padded_branch_attention = [
            [1] * len(ids) + [0] * (max_branch_len - len(ids))
            for ids in flat_branch_ids
        ]
        flat_branch_valid = [
            value for values in branch_negative_masks for value in values
        ]
        branch_idx = []
        branch_start = 0
        for num in dialogue_length:
            transition_num = max(0, num - 1)
            branch_idx.append([branch_start, branch_start + transition_num])
            branch_start += transition_num
        res = {
            "input_ids": torch.tensor(input_ids).to(self.config.device),
            "input_masks": torch.tensor(input_masks).to(self.config.device),
            "input_segments": torch.tensor(input_segments).to(self.config.device),
            "speakers": speakers,
            "label": torch.tensor(label).to(self.config.device),
            "dia_idx": dia_idx,
            "target_idx": target_idx,
            "target": target,
            "input_ids_label": torch.tensor(input_ids_label).to(self.config.device),
            "input_masks_label": torch.tensor(input_masks_label).to(self.config.device),
            "input_segments_label": torch.tensor(input_segments_label).to(self.config.device),
            "doc_id": doc_id,
            "edge_frequencies": [
                torch.tensor(
                    frequencies,
                    dtype=torch.float32,
                    device=self.config.device,
                )
                for frequencies in edge_frequencies
            ],
            "branch_negative_input_ids": torch.tensor(
                padded_branch_ids, dtype=torch.long, device=self.config.device
            ),
            "branch_negative_attention_mask": torch.tensor(
                padded_branch_attention,
                dtype=torch.long,
                device=self.config.device,
            ),
            "branch_negative_valid": torch.tensor(
                flat_branch_valid, dtype=torch.bool, device=self.config.device
            ),
            "branch_idx": branch_idx,
        }
        return res
    
    def get_data(self):
        if self.config.debug:
            train_dataset = MyDataset(self.forward('train'))[:100]
            dev_dataset = MyDataset(self.forward('dev'))[:100]
            test_dataset = MyDataset(self.forward('test'))[:100]
        else:
            train_dataset = MyDataset(self.forward('train'))
            dev_dataset = MyDataset(self.forward('dev'))
            test_dataset = MyDataset(self.forward('test'))
        train_loader = DataLoader(train_dataset, batch_size=self.config.batchsize, shuffle=True, collate_fn=self.collate_fn_new)
        dev_loader = DataLoader(dev_dataset, batch_size=self.config.batchsize, shuffle=False, collate_fn=self.collate_fn_new)
        test_loader = DataLoader(test_dataset, batch_size=self.config.batchsize, shuffle=False, collate_fn=self.collate_fn_new)
        return train_loader, dev_loader, test_loader