from exp.exp_main import Exp_Main
from rem import diagnose, pipeline
from rem.fast import Variant

import numpy as np
from numpy.lib.format import open_memmap
import torch

import hashlib
import json
import os
import sys
import time


class Exp_REM(Exp_Main):
    """REM (Residual Error Memory) on top of a frozen backbone.

    The backbone is built, trained and loaded by Exp_Main without any change.
    This class adds the stages that come after training:

        cache     forecast every origin of the timeline once with the frozen model
        diagnose  stage 1: validation-only diagnostics
        select    choose K and the weights on the validation split
        evaluate  apply the frozen selection to the test split and report

    An origin t is the index of the first target value: the input is
    timeline[t - seq_len:t] and the target is timeline[t:t + pred_len].
    """

    def __init__(self, args):
        super(Exp_REM, self).__init__(args)

    # ------------------------------------------------------------------ paths
    def _cache_dir(self, setting):
        return os.path.join(self.args.rem_cache_path, setting)

    def _result_dir(self, setting):
        path = os.path.join(self.args.rem_results_path, setting)
        os.makedirs(path, exist_ok=True)
        return path

    def _checkpoint(self, setting):
        return os.path.join(self.args.checkpoints, setting, 'checkpoint.pth')

    def _base(self):
        args = self.args
        return Variant('REM', key=args.rem_key, memory=args.rem_memory,
                       window=args.rem_window, value=args.rem_value,
                       scaled=bool(args.rem_scaled), stepwise=bool(args.rem_stepwise),
                       latest=bool(args.rem_latest), weight=args.rem_weight)

    def _options(self):
        args = self.args
        return dict(backend=args.rem_backend, batch=args.rem_batch,
                    variables=args.rem_variables)

    # ------------------------------------------------------------------ cache
    def _forward(self, batch_x, origin):
        """One forward pass with the same dispatch as Exp_Main."""
        if any(substr in self.args.model for substr in {'CycleNet', 'GTR'}):
            return self.model(batch_x, (origin % self.args.cycle).int())
        if any(substr in self.args.model for substr in {'Linear', 'MLP', 'SegRNN', 'TST'}):
            return self.model(batch_x)
        raise NotImplementedError(
            '{} needs time marks and a decoder input; extend Exp_REM.cache first'.format(
                self.args.model))

    def _chronology(self):
        """Rebuild the full timeline from the three official splits and check it."""
        seq_len, pred_len, cycle = self.args.seq_len, self.args.pred_len, self.args.cycle
        num_workers, self.args.num_workers = self.args.num_workers, 0
        data = {flag: self._get_data(flag)[0] for flag in ('train', 'val', 'test')}
        self.args.num_workers = num_workers
        train, val, test = data['train'], data['val'], data['test']
        np.testing.assert_array_equal(val.data_x[:seq_len], train.data_x[-seq_len:])
        np.testing.assert_array_equal(test.data_x[:seq_len], val.data_x[-seq_len:])
        timeline = np.concatenate((train.data_x, val.data_x[seq_len:], test.data_x[seq_len:]))
        total, train_end = len(timeline), len(train.data_x)
        val_end = train_end + len(val.data_x) - seq_len
        bounds = {'train': (0, train_end), 'val': (train_end - seq_len, val_end),
                  'test': (val_end - seq_len, total)}
        spans = {}
        for flag, (left, right) in bounds.items():
            data_set = data[flag]
            assert data_set.scale
            np.testing.assert_array_equal(data_set.scaler.mean_, train.scaler.mean_)
            np.testing.assert_array_equal(data_set.scaler.scale_, train.scaler.scale_)
            np.testing.assert_array_equal(data_set.data_x, timeline[left:right])
            np.testing.assert_array_equal(data_set.data_y, data_set.data_x)
            start, stop = left + seq_len, right - pred_len + 1
            assert len(data_set) == stop - start, flag
            for index in (0, len(data_set) - 1):   # the loader and the timeline agree
                seq_x, seq_y, _, _, cycle_index = data_set[index]
                t = start + index
                np.testing.assert_array_equal(seq_x, timeline[t - seq_len:t])
                np.testing.assert_array_equal(seq_y[-pred_len:], timeline[t:t + pred_len])
                assert int(cycle_index) == t % cycle, (flag, index)
            spans[flag] = (start, stop)
        return timeline.astype(np.float32), spans, train_end, val_end

    def cache(self, setting):
        cache_dir = self._cache_dir(setting)
        if os.path.exists(os.path.join(cache_dir, 'info.json')):
            print('cache found : {}'.format(cache_dir))
            return cache_dir
        assert self.args.features == 'M' and not self.args.use_amp
        assert not self.args.output_attention
        time_now = time.time()
        checkpoint = self._checkpoint(setting)
        print('loading model')
        self.model.load_state_dict(torch.load(checkpoint, map_location=self.device))
        self.model.requires_grad_(False)
        self.model.eval()
        with open(checkpoint, 'rb') as f:
            checkpoint_sha = hashlib.sha256(f.read()).hexdigest()

        seq_len, pred_len = self.args.seq_len, self.args.pred_len
        timeline, spans, train_end, val_end = self._chronology()
        total, variables = timeline.shape
        first, stop = seq_len, total - pred_len + 1

        pending = cache_dir.rstrip('/') + '.partial'
        os.makedirs(pending)
        np.save(os.path.join(pending, 'timeline.npy'), timeline, allow_pickle=False)
        store = open_memmap(os.path.join(pending, 'f.npy'), mode='w+', dtype=np.float32,
                            shape=(variables, stop - first, pred_len))
        series = torch.from_numpy(timeline).to(self.device)
        inputs = series.unfold(0, seq_len, 1)      # row r is timeline[r:r + seq_len]
        targets = series.unfold(0, pred_len, 1)
        test_start, test_stop = spans['test']
        sse, sae = 0.0, 0.0
        batch_size = self.args.rem_batch
        with torch.no_grad():
            for t0 in range(first, stop, batch_size):
                t1 = min(t0 + batch_size, stop)
                origin = torch.arange(t0, t1, device=self.device)
                batch_x = inputs[t0 - seq_len:t1 - seq_len].permute(0, 2, 1).contiguous()
                outputs = self._forward(batch_x, origin)[:, -pred_len:, :].float()
                assert outputs.shape == (t1 - t0, pred_len, variables)
                assert torch.isfinite(outputs).all()
                store[:, t0 - first:t1 - first] = outputs.permute(2, 0, 1).cpu().numpy()
                lo, hi = max(t0, test_start), min(t1, test_stop)
                if lo < hi:                        # score the official test origins
                    true = targets[lo:hi].permute(0, 2, 1)
                    error = (true - outputs[lo - t0:hi - t0]).double()
                    sse += float(error.pow(2).sum())
                    sae += float(error.abs().sum())
                if (t0 - first) // batch_size % 20 == 0:
                    print('\tcached origins: {0} / {1}'.format(t1, stop))
        store.flush()
        del store
        count = (test_stop - test_start) * pred_len * variables
        test_s0 = {'mse': sse / count, 'mae': sae / count}
        print('frozen backbone on test, mse:{}, mae:{}'.format(test_s0['mse'], test_s0['mae']))

        train_record = {}
        record_path = os.path.join(self._result_dir(setting), 'train.json')
        if os.path.exists(record_path):
            with open(record_path) as f:
                train_record = json.load(f)
        official = train_record.get('official_test')
        if official is not None:                   # must reproduce the official test line
            np.testing.assert_allclose([test_s0['mse'], test_s0['mae']],
                                       [official['mse'], official['mae']], rtol=0, atol=5e-6)
        data_file = os.path.join(self.args.root_path, self.args.data_path)
        with open(data_file, 'rb') as f:
            data_sha = hashlib.sha256(f.read()).hexdigest()
        info = {
            'setting': setting, 'model': self.args.model, 'dataset': self.args.data,
            'lookback': seq_len, 'horizon': pred_len, 'variables': variables,
            'total': total, 'first': first, 'origins': stop - first,
            'train_end': train_end, 'val_end': val_end, 'spans': spans,
            'cycle': self.args.cycle, 'test_s0': test_s0, 'official_test': official,
            'epochs_run': train_record.get('epochs_run'),
            'checkpoint_sha256': checkpoint_sha,
            'data_file': data_file, 'data_sha256': data_sha,
            'args': {k: v for k, v in vars(self.args).items()
                     if isinstance(v, (int, float, str, bool, list))},
            'environment': 'Python {}, PyTorch {}, NumPy {}, {}'.format(
                sys.version.split()[0], torch.__version__, np.__version__,
                torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU'),
            'cache_seconds': round(time.time() - time_now, 2),
        }
        with open(os.path.join(pending, 'info.json'), 'w') as f:
            json.dump(info, f, indent=2)
        os.rename(pending, cache_dir)
        print('cache saved : {}'.format(cache_dir))
        return cache_dir

    # ----------------------------------------------------------------- stages
    def diagnose(self, setting):
        out = os.path.join(self._result_dir(setting), 'diagnose')
        summary = diagnose.run(self._cache_dir(setting), out, setting=setting,
                               k_grid=tuple(self.args.rem_k),
                               refit=self.args.rem_refit, ridge_lam=self.args.rem_ridge_lambda,
                               seed=self.args.random_seed, **self._options())
        print(diagnose.markdown(summary))
        return summary

    def select(self, setting):
        path = pipeline.select_stage(
            self._cache_dir(setting), self._result_dir(setting), self.args.rem_suite,
            self._base(), k_grid=tuple(self.args.rem_k),
            ridge_lam=self.args.rem_ridge_lambda, refit=self.args.rem_refit,
            seed=self.args.random_seed, **self._options())
        print('selection saved : {}'.format(path))
        return path

    def evaluate(self, setting):
        result, text = pipeline.test_stage(self._cache_dir(setting), self._result_dir(setting),
                                           self.args.rem_suite, **self._options())
        print(text)
        f = open("result_rem.txt", 'a')
        f.write(setting + "  \n")
        f.write('suite:{}, backbone mse:{}, mae:{}'.format(
            self.args.rem_suite, result['S0']['mse'], result['S0']['mae']))
        for name, row in result['rows'].items():
            f.write('\n{} mse:{}, mae:{}'.format(name, row['mse'], row['mae']))
        f.write('\n')
        f.write('\n')
        f.close()
        return result
