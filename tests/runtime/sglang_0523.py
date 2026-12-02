import os
os.environ['SGLANG_OPT_USE_ONLINE_COMPRESS'] = '0'

import unittest
from itertools import product
import torch

from hcu_sglang.compat.aiter import install_aiter_compat
from hcu_sglang.environ import register_envs
install_aiter_compat()
register_envs()
from hcu_sglang.compat.sglang_0523 import install
install()
from hcu_sglang.models.deepseek.current_v4.hcu_backend import legacy_compress as legacy
from sglang.kernels.ops.attention.dsv4 import compress as current


class Sglang0523RuntimeTests(unittest.TestCase):
    def test_legacy_plan_copy_preserves_its_own_abi(self):
        self.assertIsNot(legacy.CompressorDecodePlan, current.CompressorDecodePlan)
        a = legacy.CompressorDecodePlan(4, torch.tensor([4, 8], dtype=torch.int32))
        b = legacy.CompressorDecodePlan(4, torch.tensor([5, 9], dtype=torch.int32))
        address = a.seq_lens.data_ptr()
        a.copy_(b)
        self.assertEqual(a.seq_lens.tolist(), [5, 9])
        self.assertEqual(a.seq_lens.data_ptr(), address)

    def test_legacy_prefill_planner_matches_ragged_contract(self):
        seq = [3, 8, 133]
        ext = [3, 5, 5]
        for ratio in (4, 128):
            for graph, device in product((False, True), ('cpu', 'cuda')):
                with self.subTest(ratio=ratio, graph=graph, device=device):
                    actual = legacy.CompressorPrefillPlan.generate(
                        ratio, sum(ext), torch.tensor(seq, device=device), torch.tensor(ext, device=device),
                        torch.device(device), use_cuda_graph=graph,
                    )
                    compress, write, offset = [], [], 0
                    window = ratio * (2 if ratio == 4 else 1)
                    for batch, (length, extend) in enumerate(zip(seq, ext)):
                        start = max(length // ratio * ratio - (ratio if ratio == 4 else 0), 0)
                        for j in range(extend):
                            pos = length - extend + j
                            row = [offset + j, batch, pos, window - min(j + 1, window)]
                            if (pos + 1) % ratio == 0:
                                compress.append(row)
                            if pos >= start:
                                write.append(row)
                        offset += extend
                    if graph or device == 'cuda':
                        compress += [[-1] * 4] * (sum(ext) - len(compress))
                        write += [[-1] * 4] * (sum(ext) - len(write))
                    for actual_plan, expected_plan in ((actual.compress_plan, compress), (actual.write_plan, write)):
                        rows = actual_plan.view(torch.int32).tolist()
                        if device == 'cuda':
                            self.assertEqual(sorted(rows), sorted(expected_plan))
                        else:
                            self.assertEqual(rows, expected_plan)

    def test_legacy_decode_output_and_state_match_torch(self):
        torch.manual_seed(523)
        for ratio, head in ((4, 128), (128, 512)):
            with self.subTest(ratio=ratio):
                coff = 2 if ratio == 4 else 1
                state = torch.randn(8, ratio, 2 * coff * head)
                x = torch.randn(2, 2 * coff * head)
                ape = torch.randn(ratio * coff, head)
                indices = torch.tensor([2, 5], dtype=torch.int32)
                previous = torch.tensor([1, 4], dtype=torch.int32)
                lengths = torch.tensor([ratio, 2 * ratio], dtype=torch.int32)
                expected_state = state.clone()
                expected = []
                for b, length in enumerate(lengths.tolist()):
                    expected_state[indices[b], (length - 1) % ratio] = x[b]
                    values, scores = [], []
                    for slot in range(ratio * coff):
                        pos = length - ratio * coff + slot
                        if pos < 0:
                            continue
                        page = previous[b] if pos < (length - 1) // ratio * ratio else indices[b]
                        row = expected_state[page, pos % ratio]
                        channel = 0 if ratio != 4 or slot < 4 else head
                        values.append(row[channel:channel + head])
                        scores.append(row[coff * head + channel:coff * head + channel + head] + ape[slot])
                    expected.append((torch.stack(values) * torch.stack(scores).softmax(0)).sum(0))
                device_state = state.cuda()
                plan = legacy.CompressorDecodePlan(ratio, lengths.cuda())
                output = legacy.compress_forward(
                    device_state, x.cuda(), ape.cuda(), indices.cuda(), plan,
                    previous.cuda().view(-1, 1) if ratio == 4 else previous.cuda(),
                    head_dim=head, compress_ratio=ratio,
                )
                torch.testing.assert_close(output.cpu(), torch.stack(expected), rtol=5e-5, atol=5e-5)
                torch.testing.assert_close(device_state.cpu(), expected_state, rtol=0, atol=0)

    def test_norm_rope_graph_uses_replayed_input_and_plan(self):
        torch.manual_seed(524)
        x = torch.randn(2, 128, device='cuda')
        weight = torch.randn(128, device='cuda')
        angles = torch.randn(32, 32, device='cuda')
        freqs = torch.polar(torch.ones_like(angles), angles)
        lengths = torch.tensor([4, 8], dtype=torch.int32, device='cuda')
        plan = legacy.CompressorDecodePlan(4, lengths)
        legacy.compress_fused_norm_rope_inplace(x, weight, 1e-5, freqs, plan)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            legacy.compress_fused_norm_rope_inplace(x, weight, 1e-5, freqs, plan)
        fresh = torch.randn_like(x)
        x.copy_(fresh)
        lengths.copy_(torch.tensor([9, 13], dtype=torch.int32, device='cuda'))
        expected = fresh * torch.rsqrt(fresh.square().mean(-1, keepdim=True) + 1e-5) * weight
        rotated = torch.view_as_complex(expected[:, -64:].reshape(2, 32, 2).contiguous()) * freqs[torch.tensor([8, 12], device='cuda')]
        expected[:, -64:] = torch.view_as_real(rotated).flatten(1)
        graph.replay()
        torch.cuda.synchronize()
        torch.testing.assert_close(x, expected, rtol=5e-5, atol=5e-5)


if __name__ == '__main__':
    unittest.main()
