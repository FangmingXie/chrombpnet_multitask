import numpy as np
import pandas as pd
import pyBigWig
import pyfaidx
from chrombpnet.training.utils import one_hot


def get_seq(peaks_df, genome, width):
    vals = []
    for i, r in peaks_df.iterrows():
        sequence = str(genome[r['chr']][(r['start'] + r['summit'] - width // 2):(r['start'] + r['summit'] + width // 2)])
        vals.append(sequence)
    return one_hot.dna_to_one_hot(vals)


def get_cts(peaks_df, bw, width):
    vals = []
    for i, r in peaks_df.iterrows():
        vals.append(np.nan_to_num(bw.values(r['chr'],
                                             r['start'] + r['summit'] - width // 2,
                                             r['start'] + r['summit'] + width // 2)))
    return np.array(vals)


def get_coords(peaks_df, peaks_bool):
    vals = []
    for i, r in peaks_df.iterrows():
        vals.append([r['chr'], r['start'] + r['summit'], "f", peaks_bool])
    return np.array(vals)


def load_data(bed_regions, nonpeak_regions, genome_fasta, cts_bw_files, inputlen, outputlen, max_jitter):
    """
    Load sequences and per-task counts for training/validation regions.

    cts_bw_files: list of bigwig paths, one per task.
    Returns cts as a list of arrays (one per task) instead of a single array.
    """
    assert isinstance(cts_bw_files, list), f"cts_bw_files must be a list, got {type(cts_bw_files)}"

    genome = pyfaidx.Fasta(genome_fasta)
    cts_bws = [pyBigWig.open(f) for f in cts_bw_files]

    train_peaks_seqs = None
    train_peaks_cts_list = None
    train_peaks_coords = None
    train_nonpeaks_seqs = None
    train_nonpeaks_cts_list = None
    train_nonpeaks_coords = None

    if bed_regions is not None:
        train_peaks_seqs = get_seq(bed_regions, genome, inputlen + 2 * max_jitter)
        train_peaks_cts_list = [get_cts(bed_regions, bw, outputlen + 2 * max_jitter) for bw in cts_bws]
        train_peaks_coords = get_coords(bed_regions, peaks_bool=1)

    if nonpeak_regions is not None:
        train_nonpeaks_seqs = get_seq(nonpeak_regions, genome, inputlen)
        train_nonpeaks_cts_list = [get_cts(nonpeak_regions, bw, outputlen) for bw in cts_bws]
        train_nonpeaks_coords = get_coords(nonpeak_regions, peaks_bool=0)

    for bw in cts_bws:
        bw.close()
    genome.close()

    return (train_peaks_seqs, train_peaks_cts_list, train_peaks_coords,
            train_nonpeaks_seqs, train_nonpeaks_cts_list, train_nonpeaks_coords)
