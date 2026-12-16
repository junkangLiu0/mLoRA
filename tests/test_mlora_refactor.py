"""CPU regression coverage for mLoRA's initialization and task lifecycle."""

import copy
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch
from torch import nn

from methods.mlora import Learner
from models.decomposed_mlora import Attention_LoRA, _energy_merge
from models.network_mlora import MANet
from utils.mlora_optim import build_optimizer

ROOT = Path(__file__).resolve().parents[1]
NONWHITE_MODES = (
    'aligned_split',
    'share',
    'share_dual',
    'intersection',
    'equal_energy',
    'spectral_soft',
    'orthogonal_p',
    'share_small',
    'share_adaptive',
    'share_split',
    'dual_split',
    'output_drift',
    'drift_joint',
    'aligned_adaptive',
    'share_dual_protect',
    'equal_energy_adaptive',
    'orthogonal_dynamic',
    'spectral_tradeoff',
    'drift_adaptive',
    'intersection_dynamic',
)


def options(**overrides):
    args = json.loads((ROOT / 'exps/mlora/imga20.json').read_text())
    args.update(
        device=[torch.device('cpu')],
        embd_dim=16,
        rank=4,
        total_sessions=2,
        init_cls=2,
        increment=2,
        epochs=1,
        batch_size=4,
        num_workers=0,
        adaptive_srank=False,
        tau_e=0.8,
        optim='sgd',
        use_gao=False,
    )
    args.update(overrides)
    return args


class TokenEncoder(nn.Module):
    """Small attention backbone; never loads pretrained weights or images."""

    out_dim = 16

    def __init__(self, args, attention_cls=Attention_LoRA):
        super().__init__()
        self.attention = attention_cls(16, num_heads=4, r=4, n_tasks=2)

    def forward(self, inputs, task_id, get_feat=False, get_cur_feat=False):
        return self.attention(inputs, task_id, get_feat=get_feat, get_cur_feat=get_cur_feat)


class TinyMANet(MANet):
    """Use real MANet heads, inference, and copying with the small backbone."""

    def __init__(self, args, attention_cls=Attention_LoRA):
        nn.Module.__init__(self)
        self.image_encoder = TokenEncoder(args, attention_cls)
        self.class_num = 2
        self.dim = 16
        self.classifier_pool = nn.ModuleList([nn.Linear(16, 2, bias=False) for _ in range(2)])
        self.numtask = 0
        self.use_RP = False
        self.W_rand = None
        self.weight = None


class MLoRARefactorTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.previous_threads = torch.get_num_threads()
        torch.set_num_threads(1)

    @classmethod
    def tearDownClass(cls):
        torch.set_num_threads(cls.previous_threads)

    def layer(self, **overrides):
        torch.manual_seed(1993)
        layer = Attention_LoRA(16, num_heads=4, r=4, n_tasks=2)
        layer._init_params(options(**overrides))
        old = torch.randn(16, 16)
        cur = torch.randn(16, 16)
        layer.prev_matrix = old.T @ old + torch.eye(16)
        layer.cur_matrix = cur.T @ cur + torch.eye(16)
        return layer

    def test_initialization_modes_and_frozen_factors(self):
        cases = [
            dict(RRS=False),
            dict(mlora_basis='whitened'),
            dict(mlora_basis='mapped'),
            dict(mlora_p_init='generalized', mlora_init_ridge=0.001),
        ]
        cases += [dict(mlora_p_init=mode, mlora_init_ridge=0.001) for mode in NONWHITE_MODES]
        for args in cases:
            for task in (0, 1):
                with self.subTest(args=args, task=task):
                    layer = self.layer(**args)
                    for previous_task in range(task + 1):
                        layer.before_task(previous_task)
                    layer._init_lora_weight(task)
                    layer.set_task_and_stage(task, 0)
                    unit = layer.S_lora[task]
                    self.assertTrue(torch.isfinite(unit.A_weight).all())
                    self.assertFalse(unit.A_weight.requires_grad)
                    self.assertTrue(unit.B_weight.requires_grad)
                    self.assertEqual(torch.count_nonzero(unit.B_weight).item(), 0)
                    self.assertFalse(layer.P_lora[task].B_weight.requires_grad)
                    torch.testing.assert_close(
                        unit.A_weight @ unit.A_weight.T, torch.eye(4) / 3, atol=1e-5, rtol=1e-5
                    )

    def test_generalized_ridge_and_basis_validation(self):
        layer = self.layer(mlora_p_init='generalized', mlora_init_ridge=0)
        layer.before_task(0)
        with self.assertRaisesRegex(ValueError, 'positive'):
            layer._init_lora_weight(0)
        layer = self.layer(mlora_basis='unknown')
        layer.before_task(1)
        with self.assertRaisesRegex(ValueError, 'Unknown mlora_basis'):
            layer._init_lora_weight(1)

    def test_merge_preserves_forward_and_legacy_additive_policy(self):
        for task in (0, 1):
            with self.subTest(task=task):
                layer = self.layer()
                layer.before_task(task)
                layer._init_lora_weight(task)
                with torch.no_grad():
                    layer.S_lora[task].B_weight.normal_(std=0.01)
                    inputs = torch.randn(3, 5, 16)
                    before = layer(inputs, task)
                    old_weight = layer.qkv.weight.clone()
                    expected = (
                        old_weight
                        + layer.slora_gamma
                        * layer.S_lora[task].B_weight
                        @ layer.S_lora[task].A_weight
                    )
                    layer.after_task(task)
                    torch.testing.assert_close(layer.qkv.weight, expected)
                    torch.testing.assert_close(layer(inputs, task), before)
                    self.assertEqual(torch.count_nonzero(layer.S_lora[task].B_weight).item(), 0)
                    self.assertFalse(layer.S_lora[task].B_weight.requires_grad)

        a, b = torch.randn(4, 16), torch.randn(48, 4)
        for rank in (0, 2, 4):
            result = _energy_merge(
                torch.zeros(48, 16), b, a, torch.eye(16), 10 * torch.eye(16), 3.0, 1e-5, s_rank=rank
            )
            torch.testing.assert_close(result, b @ a, rtol=0, atol=0)

    def test_sgd_adam_updates_match_original_parameter_groups(self):
        for name in ('sgd', 'adam'):
            with self.subTest(optim=name):
                torch.manual_seed(7)
                actual = nn.ModuleDict({'lora': nn.Linear(4, 2), 'head': nn.Linear(2, 2)})
                expected = copy.deepcopy(actual)
                optimizer, scheduler = build_optimizer(
                    actual, dict(optim=name), epochs=3, lr=0.01, weight_decay=0.03
                )
                groups = [
                    dict(
                        params=list(expected['lora'].parameters()),
                        lr=0.01,
                        momentum=0.9,
                        weight_decay=0.03,
                    ),
                    dict(
                        params=list(expected['head'].parameters()),
                        lr=0.01,
                        momentum=0.9,
                        weight_decay=0.03,
                    ),
                ]
                reference = (
                    torch.optim.SGD(groups)
                    if name == 'sgd'
                    else torch.optim.Adam(groups, betas=(0.9, 0.999))
                )
                reference_schedule = torch.optim.lr_scheduler.CosineAnnealingLR(reference, T_max=3)
                for _ in range(3):
                    inputs = torch.randn(3, 4)
                    for model, opt, sched in (
                        (actual, optimizer, scheduler),
                        (expected, reference, reference_schedule),
                    ):
                        opt.zero_grad()
                        model['head'](model['lora'](inputs)).square().mean().backward()
                        opt.step()
                        sched.step()
                for a, b in zip(actual.parameters(), expected.parameters()):
                    torch.testing.assert_close(a, b, rtol=0, atol=0)

    def test_two_task_training_statistics_and_spectrum(self):
        cases = [
            dict(optim=optimizer, RRS=rrs, use_gao=gao)
            for optimizer in ('sgd', 'adam', 'muon', 'muonp')
            for rrs in (False, True)
            for gao in (False, True)
        ]
        cases.append(dict(optim='muon', muon_aux_optim='sgd'))
        for config in cases:
            with self.subTest(**config), tempfile.TemporaryDirectory() as directory:
                torch.manual_seed(1993)
                args = options(**config, epochs=2, numpy_dir=directory)
                with patch('methods.mlora.MANet', TinyMANet):
                    learner = Learner(args)
                expected_history = torch.zeros(16, 16)
                for task in (0, 1):
                    learner._cur_task = task
                    learner._total_classes = (task + 1) * 2
                    learner._network.update_fc(learner._total_classes)
                    inputs = torch.randn(4, 5, 16)
                    labels = torch.tensor([0, 1, 0, 1]) + task * 2
                    loader = [(torch.arange(4), inputs, labels)]
                    learner._train(loader, loader)
                    layer = learner._network.image_encoder.attention
                    flat_inputs = inputs.reshape(-1, 16)
                    expected_history += 2 * (flat_inputs.T @ flat_inputs) / len(flat_inputs)
                    torch.testing.assert_close(layer.prev_matrix, expected_history)
                    self.assertEqual(layer.n_cur_matrix, 0)
                    self.assertEqual(torch.count_nonzero(layer.cur_matrix).item(), 0)
                    self.assertTrue(torch.isfinite(layer.prev_matrix).all())
                    learner.after_task()
                    self.assertEqual(learner._known_classes, (task + 1) * 2)
                    self.assertTrue(
                        all(not p.requires_grad for p in learner._old_network.parameters())
                    )
                with np.load(learner._numpy_record_path) as record:
                    np.testing.assert_array_equal(record['task_ids'], [1, 2])
                    self.assertEqual(record['BA_sigma_full'].shape[:2], (2, 1))

    def test_classifier_feature_only_and_detached_head_gradients(self):
        network = TinyMANet(options())
        network.numtask = 2
        features = torch.randn(3, 16, requires_grad=True)
        expected = torch.stack(
            [
                nn.functional.linear(
                    nn.functional.normalize(features, dim=1),
                    nn.functional.normalize(head.weight, dim=1),
                )
                for head in network.classifier_pool
            ],
            dim=1,
        )
        actual = network.get_logits_per_task(features, with_grad=False)
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)
        torch.testing.assert_close(
            network(features, fc_only=True), torch.cat(list(expected.unbind(1)), dim=1)
        )
        actual.square().sum().backward()
        self.assertIsNotNone(features.grad)
        self.assertTrue(all(head.weight.grad is None for head in network.classifier_pool))


if __name__ == '__main__':
    unittest.main()
