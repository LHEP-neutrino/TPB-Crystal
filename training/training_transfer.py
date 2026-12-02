"""Transfer manual labels from a baseline training run to new superpixels by pixel overlap.

Used when the superpixels change (e.g. a different SLIC setting): instead of new GMM groups and new
manual labels (training Cells 6-11), every new superpixel takes over the label that covers most of
its pixels in the baseline run. Added by LK for the slic-fix development (see documentation_LK/DEV_LOG.md).
"""
from pathlib import Path
import numpy as np
import pandas as pd
from crystal_features import FEATURE_NAMES
from crystal_pipeline import load_run

NO_LABEL = -1  # pixels whose baseline superpixel is excluded, uncertain or missing

#Which old superpixel has wich label
def _baseline_lookup(rows, n_old, reliable_cut):
    """Old superpixel label -> manual label, or NO_LABEL if not reliable """
    lookup = np.full(n_old + 1, NO_LABEL, dtype=np.int64)          # index = old superpixel label
    reliable = (rows.manual_label != 0) & (rows.gmm_probability >= reliable_cut) #both conditions must hold
    good = rows[reliable]
    lookup[good.superpixel_label.to_numpy()] = good.manual_label.to_numpy()
    return lookup

#count per new superpixel
def _majority(new_segments, label_map):
    """For each new superpixel: the most frequent pixel label and its share of ALL its pixels."""
    new_ids = new_segments.ravel()
    labels = label_map.ravel()
    values, codes = np.unique(labels, return_inverse=True)         # label values present in this image
    counts = np.zeros((new_ids.max() + 1, len(values)), dtype=np.int64)
    np.add.at(counts, (new_ids, codes), 1)                          # pixels per (new superpixel, label)
    totals = counts.sum(axis=1)
    best = counts.argmax(axis=1)
    share = np.divide(counts[np.arange(len(best)), best], totals,
                      out=np.zeros(len(best)), where=totals > 0)
    return values[best], share

#main functon
def transfer_labels(baseline_dir, run_dir, reliable_cut=0.70):
    """Write datasets/superpixels.csv and labels/cluster_labels.csv for run_dir.

    baseline_dir: training run with GMM-based manual labels (e.g. output/step1_repro_LK_001).
    run_dir: new training run after Cells 1-5 (preprocessing, colour correction, features).
    reliable_cut: baseline superpixels count as labelled only with gmm_probability >= this and label != 0.
    The overlap threshold itself is NOT applied here: the overlap share is stored in gmm_probability,
    so Cell 12/13 (GMM_PROBABILITY_CUT) decide, as for the baseline.
    """
    baseline_dir, run_dir = Path(baseline_dir), Path(run_dir)
    _, base_records = load_run(baseline_dir)
    _, records = load_run(run_dir)
    if [(r['name'], r['path']) for r in records] != [(r['name'], r['path']) for r in base_records]:
        raise ValueError('Baseline and new run must contain the same images in the same order.')
    baseline = pd.read_csv(baseline_dir / 'datasets/superpixels.csv',
                           usecols=['image_id', 'superpixel_label', 'manual_label', 'gmm_probability'])

    tables, summary = [], []
    for record in records:
        name = f"image_{record['image_id']:04d}"
        old_segments = np.load(baseline_dir / 'preprocessing' / name / 'segments.npy')
        new_segments = np.load(run_dir / 'preprocessing' / name / 'segments.npy')
        if old_segments.shape != new_segments.shape:
            raise ValueError(f'Image size differs between runs: {name}')

        # 1. Paint every pixel with the label of its baseline superpixel (NO_LABEL if not reliable).
        rows = baseline[baseline.image_id == record['image_id']]
        lookup = _baseline_lookup(rows, old_segments.max(), reliable_cut)
        label_map = lookup[old_segments]

        # 2. Majority label and its share for every new superpixel.
        majority, share = _majority(new_segments, label_map)

        # 3. One row per new superpixel, in the format of build_training_dataset (training Cell 11).
        with np.load(run_dir / 'features' / f'{name}.npz', allow_pickle=False) as saved:
            sp_labels, features = saved['labels'], saved['features']
            if saved['feature_names'].tolist() != FEATURE_NAMES:
                raise ValueError(f'Unexpected feature order: {name}')
        manual = majority[sp_labels]
        manual = np.where(manual == NO_LABEL, 0, manual)              # majority "no label" -> excluded (0)
        frame = pd.DataFrame(features, columns=FEATURE_NAMES)
        frame['image_id'], frame['name'], frame['path'] = record['image_id'], record['name'], record['path']
        frame['superpixel_index'] = np.arange(len(sp_labels))
        frame['superpixel_label'] = sp_labels
        frame['stage1_cluster'], frame['stage2_cluster'] = 0, -1      # no GMM groups: one group per image
        frame['manual_label'] = manual
        frame['stage1_probability'] = share[sp_labels]               # overlap share
        frame['stage2_probability'] = 1.0
        frame['gmm_probability'] = share[sp_labels]                  # read by the Cell 12/13 filter
        tables.append(frame)
        summary.append({'image_id': record['image_id'], 'name': record['name'], 'n_new': len(sp_labels),
                        'n_old': int(len(np.unique(old_segments))),
                        'share_reliable_pixels': float((label_map != NO_LABEL).mean()),
                        'n_overlap_ge_070': int(((share[sp_labels] >= 0.70) & (manual != 0)).sum())})

    data = pd.concat(tables, ignore_index=True)
    (run_dir / 'datasets').mkdir(parents=True, exist_ok=True)
    data.to_csv(run_dir / 'datasets/superpixels.csv', index=False)
    labels = data[['image_id', 'name', 'superpixel_index', 'superpixel_label', 'gmm_probability', 'manual_label']]
    labels = labels.rename(columns={'gmm_probability': 'overlap_share'})
    (run_dir / 'labels').mkdir(parents=True, exist_ok=True)
    labels.to_csv(run_dir / 'labels/cluster_labels.csv', index=False)
    summary = pd.DataFrame(summary)
    summary.to_csv(run_dir / 'labels/transfer_summary.csv', index=False)

    print(f'Transferred labels for {len(data)} new superpixels in {len(records)} images (baseline: {baseline_dir.name}).')
    print(f"Reliable baseline pixels: {summary.share_reliable_pixels.mean():.1%} of the image area on average.")
    print(f"New superpixels with a real label and overlap >= 0.70: {summary.n_overlap_ge_070.sum()} "
          f"(baseline eligible: {int(((baseline.manual_label != 0) & (baseline.gmm_probability >= reliable_cut)).sum())}).")
    print(f"Saved: {run_dir / 'datasets/superpixels.csv'}, {run_dir / 'labels/cluster_labels.csv'}")
    return run_dir / 'datasets/superpixels.csv'
