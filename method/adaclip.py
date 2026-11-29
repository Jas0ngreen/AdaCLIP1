from typing import Union, List, Optional
import numpy as np
import torch
from pkg_resources import packaging
from torch import nn
from torch.nn import functional as F
from .clip_model import CLIP
from .simple_tokenizer import SimpleTokenizer as _Tokenizer
from .peercal import NonLocalPeerCalibrator, PEERCAL_MODES
from sklearn.cluster import KMeans


class ProjectLayer(nn.Module):
    def __init__(self, input_dim, output_dim, num_replicas, stack=False, is_array=True):
        super(ProjectLayer, self).__init__()

        self.head = nn.ModuleList([nn.Linear(input_dim, output_dim) for _ in range(num_replicas)])
        self.num_replicas = num_replicas
        self.stack = stack
        self.is_array = is_array

    def forward(self, tokens):
        out_tokens = []
        for i in range(self.num_replicas):
            if self.is_array:
                temp = self.head[i](
                    tokens[i][:, 1:, :])  # for ViT, we exclude the class token and only extract patch tokens here.
            else:
                temp = self.head[i](tokens)

            out_tokens.append(temp)

        if self.stack:
            out_tokens = torch.stack(out_tokens, dim=1)

        return out_tokens


class PromptLayer(nn.Module):
    def __init__(self, channel, length, depth, is_text, prompting_type, enabled=True, fusion_mode="add",
                 fix_text_layer0=False):
        super(PromptLayer, self).__init__()

        self.channel = channel
        self.length = length
        self.depth = depth
        self.is_text = is_text
        self.enabled = enabled
        self.fusion_mode = fusion_mode
        self.fix_text_layer0 = fix_text_layer0
        # self.dynamic_prompts = None
        self.prompting_type = prompting_type

        # 初始化和动态prompt设置
        self.dynamic_prompts = None
        self.dynamic_gates = None
        self.static_only = False

        if self.enabled:  # only when enabled, the parameters should be constructed
            if 'S' in prompting_type:  # static prompts
                # learnable
                self.static_prompts = nn.ParameterList(
                    [nn.Parameter(torch.empty(self.length, self.channel))
                     for _ in range(self.depth)])

                for single_para in self.static_prompts:
                    nn.init.normal_(single_para, std=0.02)

            # if 'D' in prompting_type: # dynamic prompts
            #     self.dynamic_prompts = [0.] # place holder

    # def set_dynamic_prompts(self, dynamic_prompts):
    #     self.dynamic_prompts = dynamic_prompts

    def set_dynamic_prompts(self, dynamic_prompts, dynamic_gates=None):
        self.dynamic_prompts = dynamic_prompts
        self.dynamic_gates = dynamic_gates

    def set_static_only(self, enabled):
        self.static_only = enabled

    def _expand_to_target_batch(self, prompts, target_batch_size):
        current_batch_size = prompts.shape[0]

        if current_batch_size == target_batch_size:
            return prompts

        if current_batch_size == 1:
            return prompts.expand(target_batch_size, -1, -1)

        if current_batch_size > 1 and target_batch_size % current_batch_size == 0:
            repeats = target_batch_size // current_batch_size
            return prompts.repeat_interleave(repeats, dim=0)

        raise ValueError(
            f"Prompt batch size {current_batch_size} cannot be expanded "
            f"to target batch size {target_batch_size}."
        )

    def compose_prompt(self, layer_index, target_batch_size):
        has_static = "S" in self.prompting_type
        has_dynamic = "D" in self.prompting_type

        static_prompts = None
        dynamic_prompts = None

        if has_static:
            static_prompts = self.static_prompts[layer_index]
            static_prompts = static_prompts.unsqueeze(0)
            static_prompts = static_prompts.expand(
                target_batch_size,
                -1,
                -1,
            )

        if has_dynamic and not self.static_only:
            if self.dynamic_prompts is None:
                raise RuntimeError(
                    "Dynamic prompts must be generated before PromptLayer.forward()."
                )

            dynamic_prompts = self.dynamic_prompts

            if self.fusion_mode in (
                    "layer_gate",
                    "residual_layer_gate",
                    "shared_gate",
            ):
                if self.dynamic_gates is None:
                    raise RuntimeError(
                        f"dynamic_gates is required when "
                        f"fusion_mode={self.fusion_mode}."
                    )

                if self.dynamic_gates.shape[1] != self.depth:
                    raise ValueError(
                        f"Expected {self.depth} layer gates, "
                        f"but got {self.dynamic_gates.shape[1]}."
                    )

                layer_gate = self.dynamic_gates[:, layer_index]
                layer_gate = layer_gate.reshape(-1, 1, 1)
                layer_gate = layer_gate.to(dynamic_prompts.dtype)

                dynamic_prompts = layer_gate * dynamic_prompts

            dynamic_prompts = self._expand_to_target_batch(
                dynamic_prompts,
                target_batch_size,
            )

        if has_static and (self.static_only or not has_dynamic):
            return static_prompts

        if has_dynamic and not has_static:
            return dynamic_prompts

        if has_static and has_dynamic:
            return static_prompts + dynamic_prompts

        raise RuntimeError(
            "At least one of static or dynamic prompting must be enabled."
        )

    def forward_text(self, resblock, indx, x, k_x=None, v_x=None, attn_mask: Optional[torch.Tensor] = None):
        if self.enabled:
            length = self.length

            # only prompt the first J layers
            if indx < self.depth:
                textual_context = self.compose_prompt(
                    layer_index=indx,
                    target_batch_size=x.shape[1],
                )

            if indx == 0:  # for the first layer
                if self.fix_text_layer0 and indx < self.depth:
                    prefix = x[:1, :, :]
                    suffix = x[1 + length:, :, :]
                    textual_context = textual_context.permute(1, 0, 2).to(x.dtype)
                    x = torch.cat([prefix, textual_context, suffix], dim=0)
                else:
                    x = x
            else:
                if indx < self.depth:  # replace with learnalbe tokens
                    prefix = x[:1, :, :]
                    suffix = x[1 + length:, :, :]
                    textual_context = textual_context.permute(1, 0, 2)
                    textual_context = textual_context.to(x.dtype)
                    x = torch.cat([prefix, textual_context, suffix],
                                  dim=0)  # dim=0：沿序列长度维度拼接 dim=1：沿批次维度拼接 dim=2：沿隐藏层维度拼接
                else:  # keep the same
                    x = x
        else:
            x = x

        x, attn_tmp = resblock(q_x=x, k_x=k_x, v_x=v_x, attn_mask=attn_mask)

        return x, attn_tmp

    def forward_visual(self, resblock, indx, x, k_x=None, v_x=None, attn_mask: Optional[torch.Tensor] = None):
        if self.enabled:
            length = self.length

            # only prompt the first J layers
            if indx < self.depth:
                visual_context = self.compose_prompt(
                    layer_index=indx,
                    target_batch_size=x.shape[1],
                )

            if indx == 0:  # for the first layer
                visual_context = visual_context.permute(1, 0, 2)
                visual_context = visual_context.to(x.dtype)
                x = torch.cat([x, visual_context], dim=0)
            else:
                if indx < self.depth:  # replace with learnalbe tokens
                    prefix = x[0:x.shape[0] - length, :, :]
                    visual_context = visual_context.permute(1, 0, 2)
                    visual_context = visual_context.to(x.dtype)
                    x = torch.cat([prefix, visual_context], dim=0)
                else:  # keep the same
                    x = x
        else:
            x = x

        x, attn_tmp = resblock(q_x=x, k_x=k_x, v_x=v_x, attn_mask=attn_mask)

        if self.enabled:
            tokens = x[:x.shape[0] - length, :, :]
        else:
            tokens = x

        return x, tokens, attn_tmp

    def forward(self, resblock, indx, x, k_x=None, v_x=None, attn_mask: Optional[torch.Tensor] = None):
        if self.is_text:
            return self.forward_text(resblock, indx, x, k_x, v_x, attn_mask)
        else:
            return self.forward_visual(resblock, indx, x, k_x, v_x, attn_mask)


class TextEmbebddingLayer(nn.Module):
    def __init__(self, fixed):
        super(TextEmbebddingLayer, self).__init__()
        self.tokenizer = _Tokenizer()
        self.ensemble_text_features = {}
        self.prompt_normal = ['{}', 'flawless {}', 'perfect {}', 'unblemished {}', '{} without flaw',
                              '{} without defect',
                              '{} without damage']
        self.prompt_abnormal = ['damaged {}', 'broken {}', '{} with flaw', '{} with defect', '{} with damage']
        self.prompt_state = [self.prompt_normal, self.prompt_abnormal]
        self.prompt_templates = ['a bad photo of a {}.',
                                 'a low resolution photo of the {}.',
                                 'a bad photo of the {}.',
                                 'a cropped photo of the {}.',
                                 ]
        self.fixed = fixed

    def tokenize(self, texts: Union[str, List[str]], context_length: int = 77, truncate: bool = False) -> Union[
        torch.IntTensor, torch.LongTensor]:
        if isinstance(texts, str):
            texts = [texts]

        sot_token = self.tokenizer.encoder["<|startoftext|>"]
        eot_token = self.tokenizer.encoder["<|endoftext|>"]
        all_tokens = [[sot_token] + self.tokenizer.encode(text) + [eot_token] for text in texts]
        if packaging.version.parse(torch.__version__) < packaging.version.parse("1.8.0"):
            result = torch.zeros(len(all_tokens), context_length, dtype=torch.long)
        else:
            result = torch.zeros(len(all_tokens), context_length, dtype=torch.int)

        for i, tokens in enumerate(all_tokens):
            if len(tokens) > context_length:
                if truncate:
                    tokens = tokens[:context_length]
                    tokens[-1] = eot_token
                else:
                    raise RuntimeError(f"Input {texts[i]} is too long for context length {context_length}")
            result[i, :len(tokens)] = torch.tensor(tokens)

        return result

    def forward(self, model, texts, device):
        if len(texts) > 1 and not self.fixed:
            return self.encode_text_batch(model, texts, device)

        text_feature_list = []

        for indx, text in enumerate(texts):

            if self.fixed:
                if self.ensemble_text_features.get(text) is None:
                    text_features = self.encode_text(model, text, device)
                    self.ensemble_text_features[text] = text_features
                else:
                    text_features = self.ensemble_text_features[text]
            else:
                text_features = self.encode_text(model, text, device)
                self.ensemble_text_features[text] = text_features

            text_feature_list.append(text_features)

        text_features = torch.stack(text_feature_list, dim=0)
        text_features = F.normalize(text_features, dim=1)

        return text_features

    def encode_text_batch(self, model, texts, device):
        """Batched multi-sample text encoding aligned with repeat_interleave dynamic prompts."""
        batch_size = len(texts)
        clean_texts = [t.replace('-', ' ') for t in texts]
        state_embeddings = []

        for i in range(len(self.prompt_state)):
            all_sentences = []
            num_per_sample = len(self.prompt_state[i]) * len(self.prompt_templates)
            for t_str in clean_texts:
                prompted_state = [state.format(t_str) for state in self.prompt_state[i]]
                for s in prompted_state:
                    for template in self.prompt_templates:
                        all_sentences.append(template.format(s))

            tokenized = self.tokenize(all_sentences, context_length=77).to(device)
            raw_emb = model.encode_text(tokenized)  # (B * num_per_sample, C)
            raw_emb = raw_emb.view(batch_size, num_per_sample, -1)
            raw_emb = raw_emb / raw_emb.norm(dim=-1, keepdim=True)
            cls_emb = raw_emb.mean(dim=1)
            cls_emb = cls_emb / cls_emb.norm(dim=-1, keepdim=True)
            state_embeddings.append(cls_emb)

        text_features = torch.stack(state_embeddings, dim=2)  # (B, C, 2)
        text_features = F.normalize(text_features, dim=1)
        return text_features

    def encode_text(self, model, text, device):
        text_features = []
        for i in range(len(self.prompt_state)):
            text = text.replace('-', ' ')
            prompted_state = [state.format(text) for state in self.prompt_state[i]]
            prompted_sentence = []
            for s in prompted_state:
                for template in self.prompt_templates:
                    prompted_sentence.append(template.format(s))
            prompted_sentence = self.tokenize(prompted_sentence, context_length=77).to(device)

            class_embeddings = model.encode_text(prompted_sentence)

            # class_embeddings /= class_embeddings.norm(dim=-1, keepdim=True)
            class_embeddings = class_embeddings / class_embeddings.norm(dim=-1, keepdim=True)
            class_embedding = class_embeddings.mean(dim=0)
            # class_embedding /= class_embedding.norm()
            class_embedding = class_embedding / class_embedding.norm()
            text_features.append(class_embedding)

        text_features = torch.stack(text_features, dim=1)

        return text_features


# Note: the implementation of HSF is slightly different to the reported one, since we found that the upgraded one is more stable.
class HybridSemanticFusion(nn.Module):
    def __init__(self, k_clusters):
        super(HybridSemanticFusion, self).__init__()
        self.k_clusters = k_clusters
        self.n_aggregate_patch_tokens = k_clusters * 5
        self.cluster_performer = KMeans(n_clusters=self.k_clusters, n_init="auto")

    # @torch.no_grad()
    def forward(self, patch_tokens: list, anomaly_maps: list):
        anomaly_map = torch.mean(torch.stack(anomaly_maps, dim=1), dim=1)
        anomaly_map = torch.softmax(anomaly_map, dim=2)[:, :, 1]  # B, L

        # extract most abnormal feats
        selected_abnormal_tokens = []
        k = min(anomaly_map.shape[1], self.n_aggregate_patch_tokens)
        top_k_indices = torch.topk(anomaly_map, k=k, dim=1).indices
        for layer in range(len(patch_tokens)):
            selected_tokens = patch_tokens[layer]. \
                gather(dim=1, index=top_k_indices.unsqueeze(-1).
                       expand(-1, -1, patch_tokens[layer].shape[-1]))
            selected_abnormal_tokens.append(selected_tokens)

        # use kmeans to extract these centriods
        # Stack the data_preprocess
        stacked_data = torch.cat(selected_abnormal_tokens, dim=2)

        batch_cluster_centers = []
        # Perform K-Means clustering
        for b in range(stacked_data.shape[0]):
            cluster_labels = self.cluster_performer.fit_predict(stacked_data[b, :, :].detach().cpu().numpy())

            # Initialize a list to store the cluster centers
            cluster_centers = []

            # Extract cluster centers for each cluster
            for cluster_id in range(self.k_clusters):
                collected_cluster_data = []
                for abnormal_tokens in selected_abnormal_tokens:
                    cluster_data = abnormal_tokens[b, :, :][cluster_labels == cluster_id]
                    collected_cluster_data.append(cluster_data)
                collected_cluster_data = torch.cat(collected_cluster_data, dim=0)
                cluster_center = torch.mean(collected_cluster_data, dim=0, keepdim=True)
                cluster_centers.append(cluster_center)

            # Normalize the cluster centers
            cluster_centers = torch.cat(cluster_centers, dim=0)
            cluster_centers = torch.mean(cluster_centers, dim=0)
            batch_cluster_centers.append(cluster_centers)

        batch_cluster_centers = torch.stack(batch_cluster_centers, dim=0)
        batch_cluster_centers = F.normalize(batch_cluster_centers, dim=1)

        return batch_cluster_centers

        # # preprocess
        # # compute the anomaly map
        # anomaly_map = torch.mean(torch.stack(anomaly_maps, dim=1), dim=1)
        # anomaly_map = torch.softmax(anomaly_map, dim=2)[:, :, 1] # B, L
        #
        # # compute the average multi-hierarchy patch embeddings
        # avg_patch_tokens = torch.mean(torch.stack(patch_tokens, dim=0), dim=0) # B, L, C
        #
        # # Initialize a list to store the centroids of clusters with the largest anomaly scores
        # cluster_centroids = []
        #
        # # loop across the batch size
        # for b in range(avg_patch_tokens.shape[0]):
        #     # step1: group features into clusters
        #     cluster_labels = self.cluster_performer.fit_predict(avg_patch_tokens[b, :, :].detach().cpu().numpy())
        #
        #     # step2: compute the anomaly scores for individual clusters via the anomaly map
        #     # Convert cluster labels back to tensor
        #     cluster_labels = torch.tensor(cluster_labels).to(avg_patch_tokens.device)
        #     cluster_anomaly_scores = {}
        #     for label in torch.unique(cluster_labels):
        #         cluster_indices = torch.where(cluster_labels == label)[0]
        #         cluster_anomaly_scores[label.item()] = anomaly_map[b, cluster_indices].mean().item()
        #
        #     # step3: select the cluster with the largest anomaly score and then compute its centroid by averaging the
        #     # corresponding avg_patch_tokens
        #     # Find the cluster with the largest anomaly score
        #     largest_anomaly_cluster = max(cluster_anomaly_scores, key=cluster_anomaly_scores.get)
        #
        #     # Get the indices of the tokens belonging to the largest anomaly cluster
        #     largest_anomaly_cluster_indices = torch.where(cluster_labels == largest_anomaly_cluster)[0]
        #
        #     # Compute the centroid of the largest anomaly cluster by averaging the corresponding avg_patch_tokens
        #     centroid = avg_patch_tokens[b, largest_anomaly_cluster_indices, :].mean(dim=0)
        #
        #     # Append the centroid to the list of cluster centroids
        #     cluster_centroids.append(centroid)
        #
        # # Convert the list of centroids to a tensor
        # cluster_centroids = torch.stack(cluster_centroids, dim=0)
        # cluster_centroids = F.normalize(cluster_centroids, dim=1)

        # return cluster_centroids


# Gate 模块
class LayerWisePromptGate(nn.Module):
    def __init__(self, input_dim, prompting_depth):
        super().__init__()

        self.norm = nn.LayerNorm(input_dim)
        self.proj = nn.Linear(input_dim, prompting_depth)

        nn.init.zeros_(self.proj.weight)
        nn.init.zeros_(self.proj.bias)

    def forward(self, image_features):
        gate_logits = self.proj(self.norm(image_features))
        # (g_{l,b}(x) = 1 + tanh(a_{l,b}(x))) tanh[-1,1]  g[0,2]
        gates = 1.0 + torch.tanh(gate_logits)
        return gates


class SharedPromptGate(nn.Module):
    """One image-conditioned gate shared by every prompted layer and branch."""

    def __init__(self, input_dim):
        super().__init__()
        self.norm = nn.LayerNorm(input_dim)
        self.proj = nn.Linear(input_dim, 1)
        nn.init.zeros_(self.proj.weight)
        nn.init.zeros_(self.proj.bias)

    def forward(self, image_features):
        logits = self.proj(self.norm(image_features.float()))
        return logits, torch.sigmoid(logits)


class AdaCLIP(nn.Module):
    def __init__(self, freeze_clip: CLIP, text_channel: int, visual_channel: int,
                 prompting_length: int, prompting_depth: int, prompting_branch: str, prompting_type: str,
                 use_hsf: bool, k_clusters: int,
                 output_layers: list, device: str, image_size: int,
                 fusion_mode: str = "add",
                 peercal_mode: str = "none",
                 peer_excl_radius: int = 2,
                 peer_k_top: int = 10,
                 peer_alpha: float = 0.2,
                 peer_bottleneck_rank: int = 16,
                 fix_text_layer0: bool = False):
        super(AdaCLIP, self).__init__()

        if fusion_mode not in ("add", "layer_gate", "shared_gate"):
            raise ValueError(
                f"当前仅支持 add、layer_gate 和 shared_gate，收到：{fusion_mode}"
            )
        if peercal_mode not in PEERCAL_MODES:
            raise ValueError(f"Unsupported peercal_mode: {peercal_mode}. Allowed: {PEERCAL_MODES}")

        if fusion_mode in ("layer_gate", "shared_gate") and prompting_type != "SD":
            raise ValueError(
                f"{fusion_mode} 需要 prompting_type='SD'，"
                "因为它用于融合静态和动态 Prompt。"
            )

        self.fusion_mode = fusion_mode
        self.peercal_mode = peercal_mode
        self.fix_text_layer0 = fix_text_layer0

        self.freeze_clip = freeze_clip

        self.visual = self.freeze_clip.visual
        self.transformer = self.freeze_clip.transformer
        self.token_embedding = self.freeze_clip.token_embedding
        self.positional_embedding = self.freeze_clip.positional_embedding
        self.ln_final = self.freeze_clip.ln_final
        self.text_projection = self.freeze_clip.text_projection
        self.attn_mask = self.freeze_clip.attn_mask

        self.output_layers = output_layers

        self.prompting_branch = prompting_branch
        self.prompting_type = prompting_type
        self.prompting_depth = prompting_depth
        self.prompting_length = prompting_length
        self.use_hsf = use_hsf
        self.k_clusters = k_clusters

        self.static_only = False

        if 'L' in self.prompting_branch:
            self.enable_text_prompt = True
        else:
            self.enable_text_prompt = False

        if 'V' in self.prompting_branch:
            self.enable_visual_prompt = True
        else:
            self.enable_visual_prompt = False

        self.text_embedding_layer = TextEmbebddingLayer(fixed=(not self.enable_text_prompt))
        # self.text_prompter = PromptLayer(text_channel, prompting_length, prompting_depth, is_text=True,
        #                                  prompting_type=prompting_type,
        #                                  enabled=self.enable_text_prompt)
        # self.visual_prompter = PromptLayer(visual_channel, prompting_length, prompting_depth, is_text=False,
        #                                    prompting_type=prompting_type,
        #                                    enabled=self.enable_visual_prompt)
        self.text_prompter = PromptLayer(
            channel=text_channel,
            length=prompting_length,
            depth=prompting_depth,
            is_text=True,
            prompting_type=prompting_type,
            enabled=self.enable_text_prompt,
            fusion_mode=self.fusion_mode,
            fix_text_layer0=self.fix_text_layer0,
        )

        self.visual_prompter = PromptLayer(
            channel=visual_channel,
            length=prompting_length,
            depth=prompting_depth,
            is_text=False,
            prompting_type=prompting_type,
            enabled=self.enable_visual_prompt,
            fusion_mode=self.fusion_mode,
        )

        self.patch_token_layer = ProjectLayer(
            visual_channel,
            text_channel,
            len(output_layers), stack=False, is_array=True
        )

        self.cls_token_layer = ProjectLayer(
            text_channel,
            text_channel,
            1, stack=False, is_array=False
        )

        if 'D' in self.prompting_type:  # dynamic prompts
            self.dynamic_visual_prompt_generator = ProjectLayer(text_channel,
                                                                visual_channel,
                                                                prompting_length,
                                                                stack=True,
                                                                is_array=False)
            self.dynamic_text_prompt_generator = ProjectLayer(text_channel,
                                                              text_channel,
                                                              prompting_length,
                                                              stack=True,
                                                              is_array=False)

        if self.use_hsf:
            self.HSF = HybridSemanticFusion(k_clusters)
        else:
            self.HSF = None

        self.peer_calibrator: Optional[NonLocalPeerCalibrator] = None
        self.last_peercal_outputs = None
        if self.peercal_mode != "none":
            self.peer_calibrator = NonLocalPeerCalibrator(
                num_layers=len(output_layers),
                embed_dim=text_channel,
                mode=self.peercal_mode,
                excl_radius=peer_excl_radius,
                k_top=peer_k_top,
                alpha=peer_alpha,
                bottleneck_rank=peer_bottleneck_rank,
            )

        self.image_size = image_size
        self.device = device

        # 未启用Gate时的安全值，无论是否启用 Gate，这两个属性都存在。
        self.visual_gate_generator: Optional[LayerWisePromptGate] = None
        self.text_gate_generator: Optional[LayerWisePromptGate] = None
        self.shared_gate_generator: Optional[SharedPromptGate] = None
        self.shared_gate_logits = None
        self.shared_gate_weights = None
        self.condition_features = None

        if self.fusion_mode in ("layer_gate", "residual_layer_gate"):
            if self.enable_visual_prompt:
                self.visual_gate_generator = LayerWisePromptGate(
                    input_dim=text_channel,
                    prompting_depth=prompting_depth,
                )

            if self.enable_text_prompt:
                self.text_gate_generator = LayerWisePromptGate(
                    input_dim=text_channel,
                    prompting_depth=prompting_depth,
                )

        if self.fusion_mode == "shared_gate":
            self.shared_gate_generator = SharedPromptGate(text_channel)

    def generate_and_set_dynamic_prompts(self, image, gate_override=None):
        with torch.no_grad():
            image_features, _ = self.visual.forward(
                image,
                self.output_layers,
            )
        self.condition_features = image_features

        shared_gates = None
        if self.shared_gate_generator is not None:
            if gate_override is None:
                self.shared_gate_logits, weights = self.shared_gate_generator(
                    image_features
                )
            else:
                if not 0.0 <= gate_override <= 1.0:
                    raise ValueError("gate_override must be between 0 and 1")
                self.shared_gate_logits = None
                weights = image_features.new_full(
                    (image_features.shape[0], 1), gate_override
                )
            self.shared_gate_weights = weights
            shared_gates = weights.expand(-1, self.prompting_depth)
        elif gate_override is not None:
            raise ValueError("gate_override requires fusion_mode='shared_gate'")

        if self.enable_visual_prompt:
            dynamic_visual_prompts = (
                self.dynamic_visual_prompt_generator(image_features)
            )

            visual_gates = None
            if shared_gates is not None:
                visual_gates = shared_gates
            elif self.visual_gate_generator is not None:
                visual_gates = self.visual_gate_generator(image_features)

            self.visual_prompter.set_dynamic_prompts(
                dynamic_prompts=dynamic_visual_prompts,
                dynamic_gates=visual_gates,
            )

        if self.enable_text_prompt:
            dynamic_text_prompts = (
                self.dynamic_text_prompt_generator(
                    image_features
                )
            )

            text_gates = None
            if shared_gates is not None:
                text_gates = shared_gates
            elif self.text_gate_generator is not None:
                text_gates = self.text_gate_generator(
                    image_features
                )

            self.text_prompter.set_dynamic_prompts(
                dynamic_prompts=dynamic_text_prompts,
                dynamic_gates=text_gates,
            )

    def encode_image(self, image):

        x = image
        # to patches - whether to use dual patchnorm - https://arxiv.org/abs/2302.01327v1
        if self.visual.input_patchnorm:
            # einops - rearrange(x, 'b c (h p1) (w p2) -> b (h w) (c p1 p2)')
            x = x.reshape(x.shape[0], x.shape[1],
                          self.visual.grid_size[0],
                          self.visual.patch_size[0],
                          self.visual.grid_size[1],
                          self.visual.patch_size[1])
            x = x.permute(0, 2, 4, 1, 3, 5)
            x = x.reshape(x.shape[0], self.visual.grid_size[0] * self.visual.grid_size[1], -1)
            x = self.visual.patchnorm_pre_ln(x)
            x = self.visual.conv1(x)
        else:
            x = self.visual.conv1(x)  # shape = [*, width, grid, grid]
            x = x.reshape(x.shape[0], x.shape[1], -1)  # shape = [*, width, grid ** 2]
            x = x.permute(0, 2, 1)  # shape = [*, grid ** 2, width]

        # class embeddings and positional embeddings
        x = torch.cat(
            [self.visual.class_embedding.to(x.dtype) +
             torch.zeros(x.shape[0], 1, x.shape[-1], dtype=x.dtype, device=x.device),
             x], dim=1)  # shape = [*, grid ** 2 + 1, width]

        x = x + self.visual.positional_embedding.to(x.dtype)

        # a patch_dropout of 0. would mean it is disabled and this function would do nothing but return what was passed in
        x = self.visual.patch_dropout(x)
        x = self.visual.ln_pre(x)

        patch_embedding = x

        x = x.permute(1, 0, 2)  # NLD -> LND

        patch_tokens = []

        for indx, r in enumerate(self.visual.transformer.resblocks):
            x, tokens, attn_tmp = self.visual_prompter(r, indx, x, k_x=None, v_x=None, attn_mask=None)

            if (indx + 1) in self.output_layers:
                patch_tokens.append(tokens)

        x = x.permute(1, 0, 2)  # LND -> NLD
        patch_tokens = [patch_tokens[t].permute(1, 0, 2) for t in range(len(patch_tokens))]  # LND -> NLD

        if self.visual.attn_pool is not None:
            x = self.visual.attn_pool(x)
            x = self.visual.ln_post(x)
            pooled, tokens = self.visual._global_pool(x)
        else:
            pooled, tokens = self.visual._global_pool(x)
            pooled = self.visual.ln_post(pooled)

        if self.visual.proj is not None:
            pooled = pooled @ self.visual.proj

        return pooled, patch_tokens, patch_embedding

    def proj_visual_tokens(self, image_features, patch_tokens):

        # for patch tokens
        proj_patch_tokens = self.patch_token_layer(patch_tokens)
        for layer in range(len(proj_patch_tokens)):
            # proj_patch_tokens[layer] /= proj_patch_tokens[layer].norm(dim=-1, keepdim=True)
            proj_patch_tokens[layer] = proj_patch_tokens[layer] / proj_patch_tokens[layer].norm(dim=-1, keepdim=True)

        # for cls tokens
        proj_cls_tokens = self.cls_token_layer(image_features)[0]
        proj_cls_tokens = proj_cls_tokens / proj_cls_tokens.norm(dim=-1, keepdim=True)

        return proj_cls_tokens, proj_patch_tokens

    def encode_text(self, text):
        cast_dtype = self.transformer.get_cast_dtype()

        x = self.token_embedding(text).to(cast_dtype)  # [batch_size, n_ctx, d_model]

        x = x + self.positional_embedding.to(cast_dtype)
        x = x.permute(1, 0, 2)  # NLD -> LND

        for indx, r in enumerate(self.transformer.resblocks):
            # add prompt here
            x, attn_tmp = self.text_prompter(r, indx, x, k_x=None, v_x=None, attn_mask=self.attn_mask)

        x = x.permute(1, 0, 2)  # LND -> NLD
        x = self.ln_final(x)  # [batch_size, n_ctx, transformer.width]

        # take features from the eot embedding (eot_token is the highest number in each sequence)
        x = x[torch.arange(x.shape[0]), text.argmax(dim=-1)] @ self.text_projection
        return x

    def _upsample_margin_to_prob(self, patch_margin: torch.Tensor) -> torch.Tensor:
        with torch.cuda.amp.autocast(enabled=False):
            batch, num_patches = patch_margin.shape
            side = int(round(num_patches ** 0.5))
            grid = patch_margin.float().view(batch, 1, side, side)
            up = F.interpolate(grid, size=self.image_size, mode='bilinear', align_corners=True)
            return torch.sigmoid(up).clamp(min=1e-6, max=1.0 - 1e-6)

    def visual_text_similarity(self, image_feature, patch_token, text_feature, aggregation):
        if self.peer_calibrator is not None:
            out = self.peer_calibrator(
                image_feature=image_feature,
                patch_tokens=patch_token,
                text_feature=text_feature,
                hsf_module=self.HSF if self.use_hsf else None,
            )
            self.last_peercal_outputs = out
            fused_prob = self._upsample_margin_to_prob(out["fused_patch_margin"])  # (B, 1, H, W)
            score_abn = out["score_abn"]  # (B,)

            if aggregation:
                return fused_prob, score_abn

            fused_2ch = torch.cat([1.0 - fused_prob, fused_prob], dim=1)
            layer_2ch_maps = []
            for layer_margin in out["layer_patch_margins"]:
                layer_prob = self._upsample_margin_to_prob(layer_margin)
                layer_2ch_maps.append(torch.cat([1.0 - layer_prob, layer_prob], dim=1))
            score_2ch = torch.stack([1.0 - score_abn, score_abn], dim=1)
            return [fused_2ch] + layer_2ch_maps, score_2ch

        self.last_peercal_outputs = None
        anomaly_maps = []

        for layer in range(len(patch_token)):
            anomaly_map = (100.0 * patch_token[layer] @ text_feature)
            anomaly_maps.append(anomaly_map)

        if self.use_hsf:
            alpha = 0.2
            clustered_feature = self.HSF.forward(patch_token, anomaly_maps)
            # aggregate the class token and the clustered features for more comprehensive information
            cur_image_feature = alpha * clustered_feature + (1 - alpha) * image_feature
            cur_image_feature = F.normalize(cur_image_feature, dim=1)
        else:
            cur_image_feature = image_feature

        anomaly_score = (100.0 * cur_image_feature.unsqueeze(1) @ text_feature)
        anomaly_score = anomaly_score.squeeze(1)
        anomaly_score = torch.softmax(anomaly_score, dim=1)

        # NOTE: this bilinear interpolation is not unreproducible and may occasionally lead to unstable ZSAD performance.
        for i in range(len(anomaly_maps)):
            B, L, C = anomaly_maps[i].shape
            H = int(np.sqrt(L))
            anomaly_maps[i] = anomaly_maps[i].permute(0, 2, 1).view(B, 2, H, H)
            anomaly_maps[i] = F.interpolate(anomaly_maps[i], size=self.image_size, mode='bilinear', align_corners=True)

        if aggregation:  # in the test stage, we firstly aggregate logits from all hierarchies and then do the softmax normalization
            anomaly_map = torch.mean(torch.stack(anomaly_maps, dim=1), dim=1)
            anomaly_map = torch.softmax(anomaly_map, dim=1)
            anomaly_map = (anomaly_map[:, 1:, :, :] + 1 - anomaly_map[
                :, 0:1, :, :]) / 2.0  # anomaly_map[:, 1:, :, :] abnormal概率 anomaly_map[:, 0:1, :, :] normal概率
            anomaly_score = anomaly_score[:, 1]
            return anomaly_map, anomaly_score
        else:  # otherwise, we do the softmax normalization for individual hierarchies
            for i in range(len(anomaly_maps)):
                anomaly_maps[i] = torch.softmax(anomaly_maps[i], dim=1)
            return anomaly_maps, anomaly_score

    def extract_feat(self, image, cls_name, gate_override=None):
        if "D" in self.prompting_type and not self.static_only:
            self.generate_and_set_dynamic_prompts(image, gate_override=gate_override)

        if self.enable_visual_prompt:
            image_features, patch_tokens, _ = self.encode_image(image)
        else:
            with torch.no_grad():
                image_features, patch_tokens, _ = self.encode_image(image)

        if self.enable_text_prompt:
            text_features = self.text_embedding_layer(self, cls_name, self.device)
        else:
            with torch.no_grad():
                text_features = self.text_embedding_layer(self, cls_name, self.device)

        proj_cls_tokens, proj_patch_tokens = self.proj_visual_tokens(image_features, patch_tokens)

        return proj_cls_tokens, proj_patch_tokens, text_features

    @torch.cuda.amp.autocast()
    def forward(self, image, cls_name, aggregation=True, gate_override=None):
        # extract features for images and texts
        image_features, patch_tokens, text_features = self.extract_feat(
            image, cls_name, gate_override=gate_override
        )
        anomaly_map, anomaly_score = self.visual_text_similarity(image_features, patch_tokens, text_features,
                                                                 aggregation)

        if aggregation:
            anomaly_map = anomaly_map  # tensor
            anomaly_score = anomaly_score
            anomaly_map = anomaly_map.squeeze(1)

            return anomaly_map, anomaly_score
        else:
            anomaly_maps = anomaly_map  # list
            anomaly_score = anomaly_score

            return anomaly_maps, anomaly_score

    def set_static_only(self, enabled):
        self.static_only = enabled
        self.visual_prompter.set_static_only(enabled)
        self.text_prompter.set_static_only(enabled)
