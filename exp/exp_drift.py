import copy
import time

import numpy as np
import torch
from tqdm import tqdm

from data_provider.data_factory import get_dataset, get_dataloader
from data_provider.data_loader import Dataset_Recent
from exp.exp_online import Exp_Online
from util.buffer import Buffer
from util.drift_detector import DriftDetector
from util.metrics import calculate_metrics, update_metrics


class Exp_Drift(Exp_Online):
    def __init__(self, args):
        super().__init__(args)
        self.online_phases = ['test', 'online']
        self.wrap_data_kwargs.update(recent_num=1, gap=self.args.pred_len)
        self.detector = DriftDetector(
            ks_p_value_threshold=getattr(self.args, 'drift_ks_threshold', 0.05),
            uncertainty_spike_factor=getattr(self.args, 'drift_uncertainty_spike_factor', 2.0),
            uncertainty_history_size=getattr(self.args, 'drift_uncertainty_history', 50),
            min_uncertainty_history=getattr(self.args, 'drift_min_uncertainty_history', 20),
            cooldown_steps=getattr(self.args, 'drift_cooldown_steps', 10),
            consecutive_hits_required=getattr(self.args, 'drift_consecutive_hits', 1),
        )
        self.reference_buffer = Buffer(getattr(self.args, 'drift_reference_size', 32), self.device, attr_num=1)
        self.replay_buffer = Buffer(getattr(self.args, 'drift_replay_size', 128), self.device)
        self.warmup_steps = getattr(self.args, 'drift_warmup_steps', 32)
        self.mc_samples = getattr(self.args, 'drift_mc_samples', 8)
        self.adapt_steps = getattr(self.args, 'drift_adapt_steps', 8)
        self.adapt_replay_size = getattr(self.args, 'drift_adapt_replay_size', 16)
        self._configure_adaptation_scope()

    def _configure_adaptation_scope(self):
        inner_model = self._model
        inner_model.requires_grad_(False)

        def resolve_submodule(module, path):
            current = module
            for part in path.split('.'):
                if current is None or not hasattr(current, part):
                    return None
                current = getattr(current, part)
            return current

        def find_submodule_by_name(module, names):
            for module_name, submodule in module.named_modules():
                if module_name and module_name.split('.')[-1] in names:
                    return submodule
            return None

        model_scope_map = {
            'iTransformer': ['projector'],
            'PatchTST': ['model.head', 'backbone.head'],
            'TCN': ['regressor', 'backbone.regressor'],
        }
        candidate_scopes = model_scope_map.get(self.args.model, []) + [
            'head',
            'projector',
            'regressor',
            'backbone.regressor',
            'model.head',
            'model.projector',
            'backbone.head',
            'backbone.projector',
            'decoder.projection',
        ]

        adapt_module = None
        for scope in candidate_scopes:
            adapt_module = resolve_submodule(inner_model, scope)
            if adapt_module is not None:
                break

        if adapt_module is None:
            adapt_module = find_submodule_by_name(inner_model, {'head', 'projector', 'regressor', 'projection'})

        if adapt_module is None:
            raise ValueError(f'No adaptable head/projector found for model {self.args.model}.')

        adapt_module.requires_grad_(True)
        self.adapt_module = adapt_module
        trainable_params = sum(param.nelement() for param in inner_model.parameters() if param.requires_grad)
        total_params = sum(param.nelement() for param in inner_model.parameters())
        print(f'Adaptation scope: head/projector only ({trainable_params}/{total_params} trainable params)')

    def _get_data(self, flag, **kwargs):
        if flag in self.online_phases:
            if self.args.leakage:
                data_set = get_dataset(self.args, flag, self.device, wrap_class=self.args.wrap_data_class, **kwargs)
                data_loader = get_dataloader(data_set, self.args, 'online' if flag == 'test' else 'test')
            else:
                data_set = get_dataset(
                    self.args,
                    flag,
                    self.device,
                    wrap_class=self.args.wrap_data_class + [Dataset_Recent],
                    **self.wrap_data_kwargs,
                    **kwargs,
                )
                data_loader = get_dataloader(data_set, self.args, 'online')
            return data_set, data_loader
        return super()._get_data(flag, **kwargs)

    @staticmethod
    def _squeeze_batch_tensor(tensor):
        if isinstance(tensor, torch.Tensor) and tensor.dim() >= 3 and tensor.size(0) == 1:
            return tensor.squeeze(0)
        return tensor

    def _store_observation(self, current_data):
        current_context = self._squeeze_batch_tensor(current_data[0]).detach().unsqueeze(0)
        self.reference_buffer.add_data(current_context)
        replay_batch = tuple(self._squeeze_batch_tensor(item).detach().unsqueeze(0) for item in current_data)
        self.replay_buffer.add_data(*replay_batch)

    def _build_reference_window(self):
        if self.reference_buffer.is_empty():
            return None
        sample_size = min(self.reference_buffer.num_seen_examples, self.reference_buffer.buffer_size)
        reference_window = self.reference_buffer.get_data(sample_size)[0]
        return reference_window

    def _estimate_uncertainty(self, batch):
        was_training = self.model.training
        self.model.eval()
        for module in self.model.modules():
            module_name = module.__class__.__name__.lower()
            if 'dropout' in module_name:
                module.train()

        predictions = []
        with torch.no_grad():
            for _ in range(self.mc_samples):
                outputs = self.forward(batch)
                if isinstance(outputs, (tuple, list)):
                    outputs = outputs[0]
                predictions.append(outputs.detach())

        if was_training:
            self.model.train()
        else:
            self.model.eval()

        stacked = torch.stack(predictions, dim=0)
        return stacked.var(dim=0, unbiased=False).mean().item()

    def _build_adapt_batch(self, current_data):
        if self.replay_buffer.is_empty():
            return [item.to(self.device) if isinstance(item, torch.Tensor) else item for item in current_data]

        sample_size = min(self.adapt_replay_size, self.replay_buffer.num_seen_examples)
        replay_batch = self.replay_buffer.get_data(sample_size)
        current_batch = [item.to(self.device) if isinstance(item, torch.Tensor) else item for item in current_data]
        adapt_batch = []
        for current_tensor, replay_tensor in zip(current_batch, replay_batch):
            if current_tensor.dim() >= 1 and current_tensor.size(0) == 1 and replay_tensor.dim() == current_tensor.dim():
                adapt_batch.append(torch.cat([current_tensor, replay_tensor], dim=0))
            elif current_tensor.dim() >= 1 and replay_tensor.dim() == current_tensor.dim() - 1:
                adapt_batch.append(torch.cat([current_tensor, replay_tensor.unsqueeze(0)], dim=0))
            else:
                adapt_batch.append(torch.cat([current_tensor, replay_tensor], dim=0))
        return adapt_batch

    def _adapt_on_drift(self, current_data, criterion, model_optim, scaler=None):
        adapt_batch = self._build_adapt_batch(current_data)
        for _ in range(self.adapt_steps):
            self._update_online(adapt_batch, criterion, model_optim, scaler)

    def online(self, online_data=None, target_variate=None, phase='test', show_progress=False):
        self.phase = phase
        if hasattr(self.args, 'leakage') and self.args.leakage:
            if self.args.model == 'PatchTST':
                return self.online_information_leakage_PatchTST(online_data, target_variate, phase, show_progress)
            return self.online_information_leakage(online_data, target_variate, phase, show_progress)

        if online_data is None:
            online_data = get_dataset(
                self.args,
                phase,
                self.device,
                wrap_class=self.args.wrap_data_class + [Dataset_Recent],
                **self.wrap_data_kwargs,
            )
        online_loader = get_dataloader(online_data, self.args, flag='online')

        if self.args.do_predict:
            predictions = []
        statistics = {k: 0 for k in ['total', 'y_sum', 'MSE', 'MAE']}

        model_optim = self._select_optimizer()
        criterion = self._select_criterion()
        scaler = torch.cuda.amp.GradScaler() if self.args.use_amp else None

        if phase == 'test' or show_progress:
            online_loader = tqdm(online_loader, mininterval=10)

        self._benchmark_reset_peak_memory()
        self._benchmark_sync()
        benchmark_start = time.perf_counter()
        num_steps = 0
        num_drift_triggers = 0

        for step, (recent_data, current_data) in enumerate(online_loader):
            num_steps += 1
            self.model.eval()
            with torch.no_grad():
                outputs = self.forward(current_data)
                if self.args.do_predict:
                    if isinstance(outputs, (tuple, list)):
                        outputs = outputs[0]
                    predictions.append(outputs.detach().cpu().numpy())

                true = current_data[self.label_position]
                if not self.args.pin_gpu:
                    true = true.to(self.device)
                update_metrics(outputs, true, statistics, target_variate)

            current_context = self._squeeze_batch_tensor(current_data[0])
            ref_window = self._build_reference_window()
            if ref_window is not None and step >= self.warmup_steps:
                uncertainty = self._estimate_uncertainty(current_data)
                report = self.detector.detect(current_context, ref_window, uncertainty, current_step=step)
                if report.drift:
                    num_drift_triggers += 1
                    reason_text = ', '.join(report.reasons) if report.reasons else 'unknown'
                   # print(f'  [Drift Detected] step={step + 1}, reasons={reason_text}, consecutive_hits={self.detector.consecutive_hit_count}')
                    self._adapt_on_drift(current_data, criterion, model_optim, scaler)

            self._store_observation(current_data)

        metrics = calculate_metrics(statistics)
        mse, mae = metrics['MSE'], metrics['MAE']
        self._benchmark_sync()
        elapsed = time.perf_counter() - benchmark_start
        peak_alloc_mb, peak_reserved_mb = self._benchmark_peak_memory_mb()
        avg_latency = elapsed / max(num_steps, 1)
        print('Latency: total={:.6f}s, avg_step={:.6f}s, steps={}, drift_triggers={}, peak_mem_alloc={:.2f}MB, peak_mem_reserved={:.2f}MB'.format(
            elapsed, avg_latency, num_steps, num_drift_triggers, peak_alloc_mb, peak_reserved_mb))
        if phase == 'test':
            print('mse:{}, mae:{}'.format(mse, mae))
        if self.args.do_predict:
            return mse, mae, online_data, predictions
        return mse, mae, online_data
