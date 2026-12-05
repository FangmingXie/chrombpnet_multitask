from tensorflow import keras
from chrombpnet.training.utils import data_utils
import numpy as np
import math


def take_rows(A, rows, starts, width):
    """A[rows[k], starts[k] : starts[k] + width] for every k, without copying the unselected rows."""
    return A[rows[:, None], starts[:, None] + np.arange(width)]


def subsample_nonpeak_data(nonpeak_seqs, nonpeak_cts_list, nonpeak_coords, peak_data_size, negative_sampling_ratio):
    num_nonpeak_samples = int(negative_sampling_ratio * peak_data_size)
    idx = np.random.choice(len(nonpeak_seqs), size=num_nonpeak_samples, replace=False)
    return (nonpeak_seqs[idx],
            [cts[idx] for cts in nonpeak_cts_list],
            nonpeak_coords[idx])


class ChromBPNetBatchGenerator(keras.utils.Sequence):
    """
    Batch generator for multi-task ChromBPNet training.

    cts_bw_files: list of bigwig paths, one per task.
    Returns targets as a dict keyed by 'profile_task_i' and 'counts_task_i'.
    The same random crop and reverse-complement augmentation is applied across all tasks.

    delta_pairs: task pairs (i, j) for the difference loss. Adds targets 'delta_counts_i_j' = observed log counts of
    task i minus task j, and per-output sample weights: 1 everywhere, except the delta outputs, which are weighted
    1 for peaks and 0 for non-peaks (their difference is noise around zero).

    oversample_diff: each epoch, draw the top `oversample_top_frac` most differential peaks this many times (1 = off).
    A peak's differential score is the largest |observed log-count difference| between adjacent tasks (tasks are in
    chronological order), median-centred over peaks, on the central outputlen window; it is ranked within this
    generator's own peaks, so a training generator ranks training chromosomes only. The number of non-peaks per epoch
    stays tied to the number of distinct peaks.
    """

    def __init__(self, peak_regions, nonpeak_regions, genome_fasta, batch_size,
                 inputlen, outputlen, max_jitter, negative_sampling_ratio,
                 cts_bw_files, add_revcomp, return_coords, shuffle_at_epoch_start, delta_pairs=(),
                 oversample_diff=1, oversample_top_frac=0.25):

        assert isinstance(cts_bw_files, list), f"cts_bw_files must be a list, got {type(cts_bw_files)}"
        if delta_pairs and return_coords:
            raise ValueError("delta_pairs and return_coords cannot be combined (sample weights take the third slot)")

        (peak_seqs, peak_cts_list, peak_coords,
         nonpeak_seqs, nonpeak_cts_list, nonpeak_coords) = data_utils.load_data(
            peak_regions, nonpeak_regions, genome_fasta,
            cts_bw_files, inputlen, outputlen, max_jitter
        )

        self.peak_seqs = peak_seqs
        self.peak_cts_list = peak_cts_list
        self.peak_coords = peak_coords
        self.nonpeak_seqs = nonpeak_seqs
        self.nonpeak_cts_list = nonpeak_cts_list
        self.nonpeak_coords = nonpeak_coords
        self.num_tasks = len(cts_bw_files)
        for i, j in delta_pairs:
            if not (0 <= i < self.num_tasks and 0 <= j < self.num_tasks and i != j):
                raise ValueError(f"delta pair ({i}, {j}) invalid for {self.num_tasks} tasks")
        self.delta_pairs = list(delta_pairs)
        self.peak_draws = self._peak_draws(oversample_diff, oversample_top_frac, outputlen)

        self.negative_sampling_ratio = negative_sampling_ratio
        self.inputlen = inputlen
        self.outputlen = outputlen
        self.batch_size = batch_size
        self.add_revcomp = add_revcomp
        self.return_coords = return_coords
        self.shuffle_at_epoch_start = shuffle_at_epoch_start

        self.crop_revcomp_data()

    def __len__(self):
        return math.ceil(self.seqs.shape[0] / self.batch_size)

    def _peak_draws(self, factor, top_frac, outputlen):
        """Peak row indices drawn each epoch: every peak once, plus the most differential ones factor - 1 more times."""
        if not (isinstance(factor, int) and factor >= 1):
            raise ValueError(f"oversample_diff must be an integer >= 1, got {factor!r}")
        if self.peak_seqs is None:
            if factor > 1:
                raise ValueError("oversample_diff needs peaks")
            return None
        n = len(self.peak_seqs)
        if factor == 1:
            return np.arange(n)
        if not (0.0 < top_frac < 1.0):
            raise ValueError(f"oversample_top_frac must be in (0, 1), got {top_frac}")
        if self.num_tasks < 2:
            raise ValueError("oversample_diff needs at least two tasks")
        off = (self.peak_cts_list[0].shape[1] - outputlen) // 2
        logc = np.stack([np.log1p(c[:, off:off + outputlen].sum(-1)) for c in self.peak_cts_list])  # [T, n]
        delta = logc[1:] - logc[:-1]                                                               # adjacent pairs
        score = np.abs(delta - np.median(delta, axis=1, keepdims=True)).max(axis=0)
        top = np.flatnonzero(score >= np.quantile(score, 1.0 - top_frac))
        print(f"Oversampling {len(top)} of {n} peaks (top {top_frac:.0%} by adjacent |delta log counts|, "
              f"score >= {score[top].min():.3f}) x{factor}: {n + (factor - 1) * len(top)} peak draws per epoch")
        return np.concatenate([np.arange(n)] + [top] * (factor - 1))

    def _apply_crop_multi(self, seqs, cts_list, coords, rows=None):
        """Random crop with the same per-example offsets applied to seqs and all task cts arrays.
        rows: which rows to draw (repeats allowed); default all, once each."""
        if rows is None:
            rows = np.arange(seqs.shape[0])
        max_start = seqs.shape[1] - self.inputlen
        starts = np.random.choice(range(max_start + 1), size=len(rows), replace=True)

        cropped_seqs = take_rows(seqs, rows, starts, self.inputlen)
        cropped_cts_list = [take_rows(cts, rows, starts, self.outputlen) for cts in cts_list]

        new_coords = coords[rows].copy()
        new_coords[:, 1] = new_coords[:, 1].astype(int) + starts

        return cropped_seqs, cropped_cts_list, new_coords

    def _revcomp_shuffle_multi(self, seqs, cts_list, coords):
        """Reverse complement and shuffle with the same indices across all task cts arrays."""
        seqs = seqs.copy()
        cts_list = [cts.copy() for cts in cts_list]
        coords = coords.copy()

        if self.add_revcomp:
            pos_to_rc = np.random.choice(seqs.shape[0], size=int(seqs.shape[0] * 0.5), replace=False)
            seqs[pos_to_rc] = seqs[pos_to_rc, ::-1, ::-1]
            for cts in cts_list:
                cts[pos_to_rc] = cts[pos_to_rc, ::-1]
            coords[pos_to_rc, 2] = "r"

        if self.shuffle_at_epoch_start:
            perm = np.random.permutation(seqs.shape[0])
            seqs = seqs[perm]
            cts_list = [cts[perm] for cts in cts_list]
            coords = coords[perm]

        return seqs, cts_list, coords

    def crop_revcomp_data(self):
        if (self.peak_seqs is not None) and (self.nonpeak_seqs is not None):
            cropped_peak_seqs, cropped_peak_cts_list, cropped_peak_coords = self._apply_crop_multi(
                self.peak_seqs, self.peak_cts_list, self.peak_coords, self.peak_draws
            )

            if self.negative_sampling_ratio < 1.0:
                sampled_nonpeak_seqs, sampled_nonpeak_cts_list, sampled_nonpeak_coords = subsample_nonpeak_data(
                    self.nonpeak_seqs, self.nonpeak_cts_list, self.nonpeak_coords,
                    len(self.peak_seqs), self.negative_sampling_ratio
                )
            else:
                sampled_nonpeak_seqs = self.nonpeak_seqs
                sampled_nonpeak_cts_list = self.nonpeak_cts_list
                sampled_nonpeak_coords = self.nonpeak_coords

            self.seqs = np.vstack([cropped_peak_seqs, sampled_nonpeak_seqs])
            self.cts_list = [np.vstack([cp, np_]) for cp, np_ in zip(cropped_peak_cts_list, sampled_nonpeak_cts_list)]
            self.coords = np.vstack([cropped_peak_coords, sampled_nonpeak_coords])

        elif self.peak_seqs is not None:
            self.seqs, self.cts_list, self.coords = self._apply_crop_multi(
                self.peak_seqs, self.peak_cts_list, self.peak_coords, self.peak_draws
            )

        elif self.nonpeak_seqs is not None:
            self.seqs = self.nonpeak_seqs
            self.cts_list = [cts.copy() for cts in self.nonpeak_cts_list]
            self.coords = self.nonpeak_coords

        else:
            print("Both peak and non-peak arrays are empty")

        self.cur_seqs, self.cur_cts_list, self.cur_coords = self._revcomp_shuffle_multi(
            self.seqs, self.cts_list, self.coords
        )

    def __getitem__(self, idx):
        s = idx * self.batch_size
        e = (idx + 1) * self.batch_size

        batch_seq = self.cur_seqs[s:e]
        batch_coords = self.cur_coords[s:e]

        targets = {}
        for i, task_cts in enumerate(self.cur_cts_list):
            batch_cts = task_cts[s:e]
            targets[f'profile_task_{i}'] = batch_cts
            targets[f'counts_task_{i}'] = np.log(1 + batch_cts.sum(-1, keepdims=True))

        if self.delta_pairs:
            is_peak = (batch_coords[:, 3].astype(int) == 1).astype(np.float32)
            weights = {k: np.ones(len(batch_seq), dtype=np.float32) for k in targets}
            for i, j in self.delta_pairs:
                name = f'delta_counts_{i}_{j}'
                targets[name] = targets[f'counts_task_{i}'] - targets[f'counts_task_{j}']
                weights[name] = is_peak
            return (batch_seq, targets, weights)
        if self.return_coords:
            return (batch_seq, targets, batch_coords)
        else:
            return (batch_seq, targets)

    def on_epoch_end(self):
        self.crop_revcomp_data()
