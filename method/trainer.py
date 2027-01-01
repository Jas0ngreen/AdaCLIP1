import cv2
import torch
import torch.nn.functional as F
import torchvision.transforms as transforms
from scipy.ndimage import gaussian_filter

from loss import FocalLoss, BinaryDiceLoss
from tools import visualization, calculate_metric, calculate_average_metric
from tools.gate_equivalence import _rng_state, _restore_rng
from .adaclip import *
from .custom_clip import create_model_and_transforms
from .text_prototype import DEFAULT_LOCAL_KERNEL_SIZE, DEFAULT_LOCAL_RESIDUAL_COUNT, TextPrototypeAdapter


class AdaCLIP_Trainer(nn.Module):
    def __init__(
            self,
            # clip-related
            backbone, feat_list, input_dim, output_dim,

            # learning-related
            learning_rate, device, image_size,

            # model settings
            prompting_depth=3, prompting_length=2,
            prompting_branch='VL', prompting_type='SD',
            use_hsf=True, k_clusters=20,
            fusion_mode="add", gate_learning_rate=0.001,
    ):

        super(AdaCLIP_Trainer, self).__init__()

        self.device = device
        self.feat_list = feat_list
        self.output_dim = output_dim
        self.image_size = image_size
        self.fusion_mode = fusion_mode
        if gate_learning_rate <= 0:
            raise ValueError("gate_learning_rate must be positive.")
        self.gate_learning_rate = gate_learning_rate
        self.prompting_branch = prompting_branch
        self.prompting_type = prompting_type

        self.loss_focal = FocalLoss()
        self.loss_dice = BinaryDiceLoss()

        ########### different model choices
        freeze_clip, _, self.preprocess = create_model_and_transforms(backbone, image_size,
                                                                      pretrained='openai')
        freeze_clip  = freeze_clip.to(device)
        freeze_clip.eval()

        self.clip_model = AdaCLIP(freeze_clip=freeze_clip,
                                  text_channel=output_dim,
                                  visual_channel=input_dim,
                                  prompting_length=prompting_length,
                                  prompting_depth=prompting_depth,
                                  prompting_branch=prompting_branch,
                                  prompting_type=prompting_type,
                                  use_hsf=use_hsf,
                                  k_clusters=k_clusters,
                                  output_layers=feat_list,
                                  device=device,
                                  image_size=image_size,
                                  fusion_mode=self.fusion_mode).to(device)

        self.transform = transforms.Compose([
            transforms.Resize((image_size, image_size)),
            transforms.CenterCrop(image_size),
            transforms.ToTensor()
        ])

        self.preprocess.transforms[0] = transforms.Resize(size=(image_size, image_size),
                                                          interpolation=transforms.InterpolationMode.BICUBIC,
                                                          max_size=None)

        self.preprocess.transforms[1] = transforms.CenterCrop(size=(image_size, image_size))

        # update parameters
        self.base_parameter_names = [
            'text_prompter',
            'visual_prompter',
            'patch_token_layer',
            'cls_token_layer',
            'dynamic_visual_prompt_generator',
            'dynamic_text_prompt_generator',
        ]

        self.gate_parameter_names = [
            "visual_gate_generator",
            "text_gate_generator",
            "shared_gate_generator",
        ]

        self.learnable_paramter_list = (
            self.base_parameter_names
            + self.gate_parameter_names
        )

        base_parameters = []
        gate_parameters = []

        for name, parameter in self.clip_model.named_parameters():
            if any(gate_name in name for gate_name in self.gate_parameter_names):
                gate_parameters.append(parameter)
            elif any(base_name in name for base_name in self.base_parameter_names):
                base_parameters.append(parameter)

        self.params_to_update = base_parameters + gate_parameters

        optimizer_groups = [
            {
                "params": base_parameters,
                "lr": learning_rate,
                "weight_decay": 0.01,
            },
        ]

        if gate_parameters:
            optimizer_groups.append(
                {
                    "params": gate_parameters,
                    "lr": self.gate_learning_rate,
                    "weight_decay": 0.0,
                }
            )

        # build the optimizer
        self.optimizer = torch.optim.AdamW(
            optimizer_groups,
            betas=(0.5, 0.999),
        )

    def save(self, path):
        self.save_dict = {}
        for param, value in self.state_dict().items():
            for update_name in self.learnable_paramter_list:
                if update_name in param:
                    # print(f'{param}: {update_name}')
                    self.save_dict[param] = value
                    break

        torch.save(self.save_dict, path)

    def load(self, path, require_complete=False):
        state_dict = torch.load(path, map_location=self.device)
        if require_complete:
            # Saved checkpoints omit the frozen CLIP backbone, but must contain
            # every trained detector/gate tensor when restarting stage two.
            expected = {
                name for name in self.state_dict()
                if any(part in name for part in self.learnable_paramter_list)
            }
            missing = expected - set(state_dict)
            unexpected = set(state_dict) - expected
            if missing or unexpected:
                raise ValueError(
                    f"Incomplete/incompatible stage-one checkpoint: "
                    f"missing={sorted(missing)}, unexpected={sorted(unexpected)}"
                )
            invalid = [name for name, value in state_dict.items()
                       if not torch.isfinite(value).all()]
            if invalid:
                raise ValueError(f"Non-finite checkpoint tensors: {invalid}")
        has_shared_gate = any(
            "shared_gate_generator" in name for name in state_dict
        )
        if has_shared_gate and self.fusion_mode != "shared_gate":
            raise ValueError(
                "This checkpoint uses shared_gate; pass --fusion_mode shared_gate"
            )
        incompatible = self.load_state_dict(state_dict, strict=False)
        if self.fusion_mode == "shared_gate":
            missing_gate = [
                name for name in incompatible.missing_keys
                if "shared_gate_generator" in name
            ]
            if missing_gate:
                raise ValueError(
                    f"Checkpoint {path} is missing shared gate weights: {missing_gate}"
                )

    def load_baseline_for_shared_gate(self, path):
        """Explicitly import an add checkpoint, without relaxing normal load()."""
        if self.fusion_mode != "shared_gate":
            raise ValueError("Baseline import requires fusion_mode='shared_gate'")
        state = torch.load(path, map_location="cpu")
        current = self.state_dict()
        expected = {
            name for name in current
            if any(part in name for part in self.base_parameter_names)
        }
        missing, unexpected = expected - set(state), set(state) - expected
        if missing or unexpected:
            raise ValueError(
                f"Expected a complete add checkpoint without gate weights: "
                f"missing={sorted(missing)}, unexpected={sorted(unexpected)}"
            )
        invalid = [name for name, value in state.items()
                   if not isinstance(value, torch.Tensor)
                   or value.shape != current[name].shape
                   or value.dtype != current[name].dtype
                   or not torch.isfinite(value).all()]
        if invalid:
            raise ValueError(f"Invalid baseline tensor shape/dtype/value: {invalid}")
        self.load_state_dict(state, strict=False)
        gate = self.clip_model.shared_gate_generator
        # Reset explicitly even when reusing a model that previously trained a gate.
        nn.init.ones_(gate.norm.weight)
        nn.init.zeros_(gate.norm.bias)
        nn.init.zeros_(gate.proj.weight)
        nn.init.zeros_(gate.proj.bias)
        copied = self.state_dict()
        if any(not torch.equal(value, copied[name].detach().cpu())
               for name, value in state.items()):
            raise RuntimeError("Baseline checkpoint was not copied exactly")
        return len(expected)

    def attach_text_prototypes(self, mode, local_kernel_size=DEFAULT_LOCAL_KERNEL_SIZE,
                               local_residual_count=DEFAULT_LOCAL_RESIDUAL_COUNT):
        # Keep data order and evaluation RNG independent of the number of adapters.
        with torch.random.fork_rng(devices=[]):
            adapter = TextPrototypeAdapter(self.output_dim, mode, local_kernel_size, local_residual_count)
        self.clip_model.text_prototype_adapter = adapter.to(self.device)
        return self.clip_model.text_prototype_adapter

    def train_text_prototype_epoch(self, loader, optimizer, normal_weight):
        self.clip_model.eval()
        adapter = self.clip_model.text_prototype_adapter
        adapter.train()
        totals = np.zeros(3)
        for items in loader:
            image = items["img"].to(self.device)
            with torch.no_grad(), torch.cuda.amp.autocast():
                image_features, patches, text = self.clip_model.extract_feat(image, items["cls_name"])
                baseline = self.clip_model.patch_match_logits(patches, text)

            baseline = [logits.float() for logits in baseline]
            adapted = adapter(patches, text, image_features, baseline)
            maps = self.clip_model.resize_patch_logits(adapted)
            target = (items["img_mask"].to(self.device)[:, 0] > 0.5).float()
            segmentation = []
            for logits in maps:
                probabilities = logits.softmax(dim=1)
                segmentation.append(
                    self.loss_focal(probabilities, target)
                    + self.loss_dice(probabilities[:, 1], target)
                    + self.loss_dice(probabilities[:, 0], 1 - target)
                )
            task_loss = torch.stack(segmentation).mean()
            normal_loss = task_loss.new_zeros(())
            if normal_weight > 0:
                baseline_maps = self.clip_model.resize_patch_logits(baseline)
                before = torch.stack(baseline_maps).mean(dim=0).softmax(dim=1)[:, 1]
                after = torch.stack(maps).mean(dim=0).softmax(dim=1)[:, 1]
                normal = 1 - target
                normal_loss = ((after - before).relu().square() * normal).sum() / normal.sum().clamp_min(1)
            loss = task_loss + normal_weight * normal_loss
            if not torch.isfinite(loss):
                raise RuntimeError("Non-finite text prototype training loss")
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
            totals += (loss.item(), task_loss.item(), normal_loss.item())

        if not len(loader):
            raise ValueError("Text prototype training source is empty")
        return totals / len(loader)

    def detection_loss(self, anomaly_map, anomaly_score, items, return_components=False,
                       preserve_batch_dim=False):
        if not isinstance(anomaly_map, list):
            anomaly_map = [anomaly_map]

        gt = items['img_mask'].to(self.device)
        if preserve_batch_dim:
            # Opt-in diagnostic only: remove the mask channel, never the batch.
            if gt.ndim == 4 and gt.shape[1] == 1:
                gt = gt.squeeze(1)
            if gt.ndim != 3 or any(am[:, 1].shape != gt.shape for am in anomaly_map):
                raise ValueError("Batch-preserving loss requires masks [B,1,H,W] or [B,H,W] matching maps")
        else:
            gt = gt.squeeze()

        gt[gt > 0.5] = 1
        gt[gt <= 0.5] = 0

        is_anomaly = items['anomaly'].to(self.device).float()
        is_anomaly[is_anomaly > 0.5] = 1
        is_anomaly[is_anomaly <= 0.5] = 0
        loss = 0

        # classification loss
        classification_loss = self.loss_focal(anomaly_score, is_anomaly.unsqueeze(1))
        loss += classification_loss

        # seg loss
        seg_loss = 0
        for am, in zip(anomaly_map):
            seg_loss += (self.loss_focal(am, gt) + self.loss_dice(am[:, 1, :, :], gt) +
                         self.loss_dice(am[:, 0, :, :], 1-gt))

        loss += seg_loss
        if return_components:
            return {"classification": classification_loss, "segmentation": seg_loss, "total": loss}
        return loss

    def train_one_batch(self, items, gate_override=None):
        image = items['img'].to(self.device)
        cls_name = items['cls_name']
        anomaly_map, anomaly_score = self.clip_model(
            image, cls_name, aggregation=False, gate_override=gate_override
        )
        loss = self.detection_loss(anomaly_map, anomaly_score, items)

        self.optimizer.zero_grad()
        loss.backward()
        self.optimizer.step()

        return loss

    def prepare_shared_gate_training(self):
        if self.fusion_mode != "shared_gate":
            raise ValueError("Gate utility training requires fusion_mode='shared_gate'")
        for parameter in self.clip_model.parameters():
            parameter.requires_grad_(False)
            # requires_grad=False does not clear gradients from stage one.
            parameter.grad = None
        gate_parameters = list(self.clip_model.shared_gate_generator.parameters())
        for parameter in gate_parameters:
            parameter.requires_grad_(True)
        self.params_to_update = gate_parameters
        # Do not retain the base parameters or their Adam momentum/weight decay.
        self.optimizer = torch.optim.AdamW(
            gate_parameters, lr=self.gate_learning_rate,
            betas=(0.5, 0.999), weight_decay=0.0,
        )
        # Match the non-gate tensors included by save(). The large frozen CLIP
        # backbone is excluded; its requires_grad/optimizer membership is checked
        # separately below, without a second full backbone copy in CPU memory.
        self._shared_gate_frozen_state = {
            name: value.detach().cpu().clone()
            for name, value in self.state_dict().items()
            if "shared_gate_generator" not in name
            and any(part in name for part in self.learnable_paramter_list)
        }
        self.assert_shared_gate_frozen()

    def assert_shared_gate_frozen(self):
        """Fail before saving if stage two changes the saved detector tensors."""
        if not hasattr(self, "_shared_gate_frozen_state"):
            raise RuntimeError("Call prepare_shared_gate_training() before gate training")
        gate_ids = {id(p) for p in self.clip_model.shared_gate_generator.parameters()}
        optimized_ids = {id(p) for group in self.optimizer.param_groups
                         for p in group["params"]}
        if optimized_ids != gate_ids:
            raise RuntimeError("Stage-two optimizer must contain only shared gate parameters")
        invalid = [name for name, p in self.clip_model.named_parameters()
                   if id(p) not in gate_ids and (p.requires_grad or p.grad is not None)]
        if invalid:
            raise RuntimeError(f"Non-gate parameters not fully frozen: {invalid}")
        current = self.state_dict()
        changed = [name for name, before in self._shared_gate_frozen_state.items()
                   if not torch.equal(before, current[name].detach().cpu())]
        if changed:
            raise RuntimeError(f"Non-gate checkpoint tensors changed during stage two: {changed}")
        return len(self._shared_gate_frozen_state)

    def train_shared_gate_batch(self, items, utility_temperature, task_weight):
        image = items['img'].to(self.device)
        if image.shape[0] != 1:
            raise ValueError("Shared gate utility training currently requires batch size 1")
        cls_name = items['cls_name']
        # Legacy detection_loss thresholds labels in-place. Do not share them
        # between teacher endpoints or the optional differentiable task loss.
        def targets():
            return {**items, 'img_mask': items['img_mask'].clone(),
                    'anomaly': items['anomaly'].clone()}

        with torch.no_grad():
            paired_rng = _rng_state()
            static_map, static_score = self.clip_model(
                image, cls_name, aggregation=False, gate_override=0.0
            )
            static_loss = self.detection_loss(static_map, static_score, targets(), preserve_batch_dim=True)
            _restore_rng(paired_rng)
            dynamic_map, dynamic_score = self.clip_model(
                image, cls_name, aggregation=False, gate_override=1.0
            )
            dynamic_loss = self.detection_loss(dynamic_map, dynamic_score, targets(), preserve_batch_dim=True)
            if not torch.isfinite(static_loss).all() or not torch.isfinite(dynamic_loss).all():
                raise RuntimeError("Non-finite gate endpoint loss")
            utility_target = torch.sigmoid(
                (static_loss - dynamic_loss) / utility_temperature
            )

        gated_map = gated_score = None
        if task_weight > 0:
            _restore_rng(paired_rng)
            gated_map, gated_score = self.clip_model(
                image, cls_name, aggregation=False
            )
            gate_logits = self.clip_model.shared_gate_logits
        else:
            gate_logits, _ = self.clip_model.shared_gate_generator(
                self.clip_model.condition_features
            )
        utility_loss = F.binary_cross_entropy_with_logits(
            gate_logits.reshape(-1), utility_target.reshape(-1)
        )
        loss = utility_loss
        if task_weight > 0:
            loss = loss + task_weight * self.detection_loss(
                gated_map, gated_score, targets(), preserve_batch_dim=True
            )

        if not torch.isfinite(loss).all() or not torch.isfinite(gate_logits).all():
            raise RuntimeError("Non-finite gate training loss/logits")
        self.last_gate_batch_statistics = {
            'utility_target': utility_target.detach().item(),
            'gate': gate_logits.detach().sigmoid().item(),
            'static_loss': static_loss.item(), 'dynamic_loss': dynamic_loss.item(),
            'loss_delta': (static_loss - dynamic_loss).item(),
        }

        self.optimizer.zero_grad(set_to_none=True)
        loss.backward()
        self.optimizer.step()
        return loss

    def train_direct_gate_batch(self, items):
        """Actual gated task loss only: no endpoint teacher and no BCE."""
        image = items['img'].to(self.device)
        if image.shape[0] != 1:
            raise ValueError("Direct gate training requires batch size 1")
        maps, scores = self.clip_model(image, items['cls_name'], aggregation=False)
        targets = {**items, 'img_mask': items['img_mask'].clone(), 'anomaly': items['anomaly'].clone()}
        components = self.detection_loss(maps, scores, targets, return_components=True,
                                         preserve_batch_dim=True)
        gate = self.clip_model.shared_gate_logits.sigmoid()
        if not all(torch.isfinite(value).all() for value in (*components.values(), gate)):
            raise RuntimeError("Non-finite direct gate loss/output")
        loss = components['total']
        self.optimizer.zero_grad(set_to_none=True)
        loss.backward()
        grads = [p.grad for p in self.clip_model.shared_gate_generator.parameters() if p.grad is not None]
        if not grads or any(not torch.isfinite(g).all() for g in grads):
            raise RuntimeError("Missing or non-finite direct gate gradients")
        self.last_gate_batch_statistics = {k: v.detach().item() for k, v in components.items()}
        self.last_gate_batch_statistics['gate'] = gate.detach().item()
        self.optimizer.step()
        return loss

    def train_epoch(self, loader, stage="standard", utility_temperature=1.0,
                    task_weight=1.0):
        if stage in ("gate", "gate_direct"):
            self.assert_shared_gate_frozen()
            self.clip_model.eval()
        else:
            self.clip_model.train()
        loss_list = []
        gate_records = []
        for items in loader:
            if stage == "dual":
                gate_override = float(torch.randint(0, 2, ()).item())
                loss = self.train_one_batch(items, gate_override=gate_override)
            elif stage == "gate":
                loss = self.train_shared_gate_batch(
                    items, utility_temperature, task_weight
                )
                gate_records.append(self.last_gate_batch_statistics)
            elif stage == "standard":
                loss = self.train_one_batch(items)
            elif stage == 'gate_direct':
                loss = self.train_direct_gate_batch(items)
                gate_records.append(self.last_gate_batch_statistics)
            else:
                raise ValueError(f"Unknown training stage: {stage}")
            loss_list.append(loss.item())

        if stage in ('gate', 'gate_direct'):
            if not gate_records:
                raise ValueError("Gate training source loader is empty")
            self.last_gate_training_statistics = {}
            for name in gate_records[0]:
                values = torch.tensor([row[name] for row in gate_records], dtype=torch.float64)
                stats = {'count': len(gate_records), 'mean': values.mean().item(),
                         'std': values.std(unbiased=False).item(),
                         'min': values.min().item(), 'max': values.max().item()}
                if name in ('utility_target', 'gate'):
                    stats.update(near0=(values < .05).double().mean().item(),
                                 near1=(values > .95).double().mean().item())
                self.last_gate_training_statistics[name] = stats

        return np.mean(loss_list)

    @staticmethod
    def summarize_gate_values(gate_values):
        gate_statistics = {}

        for branch, collected_gates in gate_values.items():
            if not collected_gates:
                continue

            gates = torch.cat(collected_gates, dim=0)
            branch_statistics = []

            for layer in range(gates.shape[1]):
                values = gates[:, layer]
                branch_statistics.append(
                    {
                        'mean': values.mean().item(),
                        'std': values.std(unbiased=False).item(),
                        'min': values.min().item(),
                        'max': values.max().item(),
                        'p01': torch.quantile(values, 0.01).item(),
                        'p99': torch.quantile(values, 0.99).item(),
                        'near0': (values < 0.05).float().mean().item(),
                        'near2': (values > 1.95).float().mean().item(),
                    }
                )

            gate_statistics[branch] = branch_statistics

        return gate_statistics

    @torch.no_grad()
    def evaluation(self, dataloader, obj_list, save_fig, save_fig_dir=None,
                   collect_gate_stats=False, gate_override=None):
        self.clip_model.eval()

        self.last_gate_statistics = {}
        gate_values = None
        if collect_gate_stats:
            if self.fusion_mode == "shared_gate":
                gate_values = {'shared': []}
            else:
                gate_values = {'visual': [], 'text': []}

        results = {}
        results['cls_names'] = []
        results['imgs_gts'] = []
        results['anomaly_scores'] = []
        results['imgs_masks'] = []
        results['anomaly_maps'] = []
        results['imgs'] = []
        results['names'] = []

        with torch.no_grad(), torch.cuda.amp.autocast():
            image_indx = 0
            for indx, items in enumerate(dataloader):
                if save_fig:
                    path = items['img_path']
                    for _path in path:
                        vis_image = cv2.resize(cv2.imread(_path), (self.image_size, self.image_size))
                        results['imgs'].append(vis_image)
                    cls_name = items['cls_name']
                    for _cls_name in cls_name:
                        image_indx += 1
                        results['names'].append('{:}-{:03d}'.format(_cls_name, image_indx))

                image = items['img'].to(self.device)
                cls_name = items['cls_name']
                results['cls_names'].extend(cls_name)
                gt_mask = items['img_mask']
                gt_mask[gt_mask > 0.5], gt_mask[gt_mask <= 0.5] = 1, 0

                for _gt_mask in gt_mask:
                    results['imgs_masks'].append(_gt_mask.squeeze(0).numpy())  # px

                # pixel level
                anomaly_map, anomaly_score = self.clip_model(
                    image, cls_name, aggregation=True,
                    gate_override=gate_override,
                )

                if gate_values is not None:
                    if self.fusion_mode == "shared_gate":
                        gate_values['shared'].append(
                            self.clip_model.shared_gate_weights.detach().float().cpu()
                        )
                    else:
                        visual_gates = self.clip_model.visual_prompter.dynamic_gates
                        text_gates = self.clip_model.text_prompter.dynamic_gates

                        if visual_gates is not None:
                            gate_values['visual'].append(
                                visual_gates.detach().float().cpu()
                            )

                        if text_gates is not None:
                            gate_values['text'].append(
                                text_gates.detach().float().cpu()
                            )

                anomaly_map = anomaly_map.cpu().numpy()
                anomaly_score = anomaly_score.cpu().numpy()

                for _anomaly_map, _anomaly_score in zip(anomaly_map, anomaly_score):
                    _anomaly_map = gaussian_filter(_anomaly_map, sigma=4)
                    results['anomaly_maps'].append(_anomaly_map)
                    results['anomaly_scores'].append(_anomaly_score)

                is_anomaly = np.array(items['anomaly'])
                for _is_anomaly in is_anomaly:
                    results['imgs_gts'].append(_is_anomaly)

        # visualization
        if save_fig:
            print('saving fig.....')
            visualization.plot_sample_cv2(
                results['names'],
                results['imgs'],
                {'AdaCLIP': results['anomaly_maps']},
                results['imgs_masks'],
                save_fig_dir
            )

        metric_dict = dict()
        for obj in obj_list:
            metric_dict[obj] = dict()

        for obj in obj_list:
            metric = calculate_metric(results, obj)
            obj_full_name = f'{obj}'
            metric_dict[obj_full_name] = metric

        metric_dict['Average'] = calculate_average_metric(metric_dict)

        if gate_values is not None:
            self.last_gate_statistics = self.summarize_gate_values(gate_values)

        return metric_dict
