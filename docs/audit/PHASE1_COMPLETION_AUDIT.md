# PHASE1_COMPLETION_AUDIT.md - Read-Only Verification Before Phase 3

**Mode:** Read-only repository, checkpoint, config, metric, and environment audit (no training, no checkpoint edits, no git push, no release changes).


## 1. Remote & Release Synchronization Status

- **Local `HEAD` (`master`):** `03e24efbe713e9b1d6b325348f49566efbc97c25`
- **`origin/master`:** `83e1bd257b64223e2b98b16abe831e7946d5e6f2`
- **Ahead/Behind (`HEAD...origin/master`):** `1	0`
- **GitHub Release `v1.0-assets` via `gh` CLI:** Could not verify directly (`rc=-1`, `[Errno 2] No such file or directory: 'gh'`). Check GitHub web UI / release archive manually.

### Local Artifact Hashes (`repo_master`)
- `artifacts/best.pt`: `8d2fd2c1927610ba952938151d6c66bb2701ce2e9feb2a6a1dfd12d529769cd3` (17,476,407 bytes)
- `artifacts/mvnn_whitening.npz`: `870fb930c5923b24fa079006a71ebdcc3913796c387c7da21002bed98c66d30e` (64,474 bytes)
- `artifacts/gallery_features.npz`: `24ac4b91c80602bff23f408736dfeccdaf1e8bf5de268e6fb239988e347ec784` (736,744 bytes)
- `artifacts/test_metrics_signal_averaged.json`: `08713c0d17db1017987dfb4abb0369d1411354e99104c9c2c43d80e05f0db470` (2,572 bytes)
- `artifacts/insigh
ts_rank_table.csv`: `d870c4479a96d1c5c51a515f61ae83841a488b4a08f2745c3714c28642076d39` (20,475 bytes)
- `data/benchmark_lite.npz`: `69efc65725e720ea234d0abd02065e45440d7c8295de90c5e68d6dbec8569e67` (56,761,454 bytes)

## 2. Checkpoint Recovery & Embedded Metadata Inspection

- **`.pt` files found across searched paths:** 7

### Checkpoint: `/home/nik/codes/projects/nuro_vision_new/backups/repo_master_best_gnn_s42.pt`
- Size: `18,340,905` bytes | SHA-256: `ea728a6350b35e1a044e23fee9d0f28ce1ad7398fc507b8fd820f1df49dad6c4`
- Top-level keys: `['model', 'config', 'epoch', 'metrics', 'num_subjects', 'mvnn']`
- `epoch`: `42`
- `config`: `{'dataset': {'bids_root': 'C:/things_eeg2/sub-01', 'stimuli_dir': 'C:/things_eeg2/sub-01/stimuli', 'stimuli_tsv': 'C:/things_eeg2/sub-01/stimuli/stimuli.tsv', 'training_zip': None, 'training_images_dir': 'C:/things_eeg2/sub-01/stimuli/training_images_full', 'test_images_dir': 'C:/things_eeg2/sub-01/stimuli/test_images', 'processed_dir': '/tmp/nv_data/processed_wide', 'embeddings_dir': '/kaggle/working/emb/b32q', 'splits_dir': 'data/splits', 'subject': 'sub-01', 'session': None, 'subjects': ['sub-01'], 'sessions': None}, 'preprocessing': {'original_sfreq': 1000.0, 'target_sfreq': 250.0, 'filter... [truncated]`

### Checkpoint: `/home/nik/codes/projects/nuro_vision_new/backups/v1_conformer_ep14.pt`
- Size: `21,314,795` bytes | SHA-256: `4ccf373e9fcb37c16e7b1f0bf0c6ae6474b081c83833f79c58301111f669ae2f`
- Top-level keys: `['model', 'config', 'epoch', 'metrics', 'num_subjects']`
- `epoch`: `14`
- `config`: `{'dataset': {'processed_dir': '/kaggle/working/processed', 'embeddings_dir': '/kaggle/working/embeddings', 'subjects': ['sub-01']}, 'preprocessing': {'original_sfreq': 1000.0, 'target_sfreq': 250.0, 'filter_low': 0.5, 'filter_high': 40.0, 'notch_freq': 50.0, 'epoch_start': -0.1, 'epoch_end': 0.8, 'baseline_start': -0.1, 'baseline_end': 0.0, 'normalization': 'trial_zscore', 'expected_channels': 63}, 'vision': {'dinov2_model': 'dinov2_vits14', 'clip_model': 'ViT-B-32', 'clip_pretrained': 'openai', 'dinov2_dim': 384, 'clip_dim': 512, 'image_embed_dim': 512, 'cache_batch_size': 32}, 'eeg_model': {... [truncated]`

### Checkpoint: `/home/nik/codes/projects/nuro_vision_new/incoming/checkpoint/gnn_conformer_s42_best.pt`
- Size: `18,340,905` bytes | SHA-256: `ea728a6350b35e1a044e23fee9d0f28ce1ad7398fc507b8fd820f1df49dad6c4`
- Top-level keys: `['model', 'config', 'epoch', 'metrics', 'num_subjects', 'mvnn']`
- `epoch`: `42`
- `config`: `{'dataset': {'bids_root': 'C:/things_eeg2/sub-01', 'stimuli_dir': 'C:/things_eeg2/sub-01/stimuli', 'stimuli_tsv': 'C:/things_eeg2/sub-01/stimuli/stimuli.tsv', 'training_zip': None, 'training_images_dir': 'C:/things_eeg2/sub-01/stimuli/training_images_full', 'test_images_dir': 'C:/things_eeg2/sub-01/stimuli/test_images', 'processed_dir': '/tmp/nv_data/processed_wide', 'embeddings_dir': '/kaggle/working/emb/b32q', 'splits_dir': 'data/splits', 'subject': 'sub-01', 'session': None, 'subjects': ['sub-01'], 'sessions': None}, 'preprocessing': {'original_sfreq': 1000.0, 'target_sfreq': 250.0, 'filter... [truncated]`

### Checkpoint: `/home/nik/codes/projects/nuro_vision_new/incoming/option_c/best.pt`
- Size: `17,476,407` bytes | SHA-256: `8d2fd2c1927610ba952938151d6c66bb2701ce2e9feb2a6a1dfd12d529769cd3`
- Top-level keys: `['model', 'config', 'epoch', 'metrics', 'num_subjects', 'mvnn']`
- `epoch`: `29`
- `config`: `{'dataset': {'bids_root': 'C:/things_eeg2/sub-01', 'stimuli_dir': '/kaggle/input/datasets/sarampallivamshith/neurovision-stimuli/stimuli', 'stimuli_tsv': '/kaggle/input/datasets/sarampallivamshith/neurovision-stimuli/stimuli/stimuli.tsv', 'training_zip': None, 'training_images_dir': '/kaggle/input/datasets/sarampallivamshith/neurovision-stimuli/stimuli/training_images_full', 'test_images_dir': '/kaggle/input/datasets/sarampallivamshith/neurovision-stimuli/stimuli/test_images', 'processed_dir': '/tmp/nv_data/processed_wide', 'embeddings_dir': '/kaggle/working/emb/b32q', 'splits_dir': 'data/spli... [truncated]`

### Checkpoint: `/home/nik/codes/projects/nuro_vision_new/repo/artifacts/best.pt`
- Size: `18,340,905` bytes | SHA-256: `ea728a6350b35e1a044e23fee9d0f28ce1ad7398fc507b8fd820f1df49dad6c4`
- Top-level keys: `['model', 'config', 'epoch', 'metrics', 'num_subjects', 'mvnn']`
- `epoch`: `42`
- `config`: `{'dataset': {'bids_root': 'C:/things_eeg2/sub-01', 'stimuli_dir': 'C:/things_eeg2/sub-01/stimuli', 'stimuli_tsv': 'C:/things_eeg2/sub-01/stimuli/stimuli.tsv', 'training_zip': None, 'training_images_dir': 'C:/things_eeg2/sub-01/stimuli/training_images_full', 'test_images_dir': 'C:/things_eeg2/sub-01/stimuli/test_images', 'processed_dir': '/tmp/nv_data/processed_wide', 'embeddings_dir': '/kaggle/working/emb/b32q', 'splits_dir': 'data/splits', 'subject': 'sub-01', 'session': None, 'subjects': ['sub-01'], 'sessions': None}, 'preprocessing': {'original_sfreq': 1000.0, 'target_sfreq': 250.0, 'filter... [truncated]`

### Checkpoint: `/home/nik/codes/projects/nuro_vision_new/repo/artifacts/best_old_backup.pt`
- Size: `21,314,795` bytes | SHA-256: `4ccf373e9fcb37c16e7b1f0bf0c6ae6474b081c83833f79c58301111f669ae2f`
- Top-level keys: `['model', 'config', 'epoch', 'metrics', 'num_subjects']`
- `epoch`: `14`
- `config`: `{'dataset': {'processed_dir': '/kaggle/working/processed', 'embeddings_dir': '/kaggle/working/embeddings', 'subjects': ['sub-01']}, 'preprocessing': {'original_sfreq': 1000.0, 'target_sfreq': 250.0, 'filter_low': 0.5, 'filter_high': 40.0, 'notch_freq': 50.0, 'epoch_start': -0.1, 'epoch_end': 0.8, 'baseline_start': -0.1, 'baseline_end': 0.0, 'normalization': 'trial_zscore', 'expected_channels': 63}, 'vision': {'dinov2_model': 'dinov2_vits14', 'clip_model': 'ViT-B-32', 'clip_pretrained': 'openai', 'dinov2_dim': 384, 'clip_dim': 512, 'image_embed_dim': 512, 'cache_batch_size': 32}, 'eeg_model': {... [truncated]`

### Checkpoint: `/home/nik/codes/projects/nuro_vision_new/repo_master/artifacts/best.pt`
- Size: `17,476,407` bytes | SHA-256: `8d2fd2c1927610ba952938151d6c66bb2701ce2e9feb2a6a1dfd12d529769cd3`
- Top-level keys: `['model', 'config', 'epoch', 'metrics', 'num_subjects', 'mvnn']`
- `epoch`: `29`
- `config`: `{'dataset': {'bids_root': 'C:/things_eeg2/sub-01', 'stimuli_dir': '/kaggle/input/datasets/sarampallivamshith/neurovision-stimuli/stimuli', 'stimuli_tsv': '/kaggle/input/datasets/sarampallivamshith/neurovision-stimuli/stimuli/stimuli.tsv', 'training_zip': None, 'training_images_dir': '/kaggle/input/datasets/sarampallivamshith/neurovision-stimuli/stimuli/training_images_full', 'test_images_dir': '/kaggle/input/datasets/sarampallivamshith/neurovision-stimuli/stimuli/test_images', 'processed_dir': '/tmp/nv_data/processed_wide', 'embeddings_dir': '/kaggle/working/emb/b32q', 'splits_dir': 'data/spli... [truncated]`

- **Other archive/weight files found (`.pth`, `.ckpt`, `.zip`, `.tar.gz`):** 4
  - `/home/nik/codes/projects/nuro_vision_new/incoming/best.zip` (18,340,905 bytes)
  - `/home/nik/codes/projects/nuro_vision_new/incoming/option_c_bundle.zip` (16,828,808 bytes)
  - `/home/nik/codes/projects/nuro_vision_new/incoming/step4_architectures_results.zip` (13,900 bytes)
  - `/home/nik/codes/projects/nuro_vision_new/neurovision_bucket2.zip` (93,300 bytes)

## 3. Metric JSON Files Provenance

- **Metric JSON files found:** 6

### Metric File: `/home/nik/codes/projects/nuro_vision_new/incoming/option_c/test_metrics.json`
```json
{
  "run_name": "b32q_linear_head_s42",
  "best_epoch": 29,
  "metrics": {
    "n_trials": 16224.0,
    "n_images": 200.0,
    "trial_e2i_recall@1": 0.05078895390033722,
    "trial_e2i_recall@5": 0.16469427943229675,
    "trial_e2i_recall@10": 0.25770464539527893,
    "trial_e2i_mrr": 0.12199986726045609,
    "trial_e2i_median_rank": 31.0,
    "trial_e2i_mean_rank": 48.32322311401367,
    "trial_e2i_mean_pair_cosine": 0.11800628155469894,
    "trial_e2i_chance_recall@1": 0.005,
    "e2i_recall@1": 0.23999999463558197,
    "e2i_recall@5": 0.5649999976158142,
    "e2i_recall@10": 0.7400000095367432,
    "e2i_mrr": 0.39091813564300537,
    "e2i_median_rank": 4.0,
    "e2i_mean_rank": 10.28499984741211,
    "e2i_mean_pair_cosine": 0.3235635757446289,
    "e2i_chance_recall@1": 0.005,
    "i2e_recall@1": 0.4300000071525574,
    "i2e_recall@5": 0.7400000095367432,
    "i2e_recall@10": 0.8500000238418579,
    "i2e_mrr": 0.5664362907409668,
    "i2e_median_rank": 2.0,
    "i2e_mean_rank": 6.735000133514404,
    "i2e_mean_pair_cosine": 0.3235635757446289,
    "i2e_chance_recall@1": 0.005
  },
  "signal_averaged": {
    "n_images": 200,
    "min_repeats": 80,
    "all_repeats": {
      "recall@1": 0.25999999046325684,
      "recall@5": 0.5799999833106995,
      "recall@10": 0.75,
      "mrr": 0.4132196307182312,
      "median_rank": 4.0,
      "mean_rank": 9.994999885559082,
      "mean_pair_cosine": 0.26675689220428467,
      "chance_recall@1": 0.005
    },
    "curve": {
      "1": {
        "recall@1": 0.041999999433755875,
        "recall@5": 0.15949999913573265,
        "recall@10": 0.24349999874830247,
        "mrr": 0.11516360342502593,
        "median_rank": 32.4,
        "mean_rank": 49.19549980163574,
        "mean_pair_cosine": 0.11592264473438263,
        "chance_recall@1": 0.004999999999999999
      },
      "2": {
        "recall@1": 0.07500000037252903,
        "recall@5": 0.21400000005960465,
        "recall@10": 0.3280000016093254,
        "mrr": 0.15958943143486976,
        "median_rank": 21.1,
        "mean_rank": 37.56349983215332,
        "mean_pair_cosine": 0.1440140798687935,
        "chance_recall@1": 0.004999999999999999
      },
      "5": {
        "recall@1": 0.13800000101327897,
        "recall@5": 0.34550000429153443,
        "recall@10": 0.4955000013113022,
        "mrr": 0.24909763038158417,
        "median_rank": 10.5,
        "mean_rank": 23.823999977111818,
        "mean_pair_cosine": 0.19012994468212127,
        "chance_recall@1": 0.004999999999999999
      },
      "10": {
        "recall@1": 0.17949999868869781,
        "recall@5": 0.4314999967813492,
        "recall@10": 0.5870000064373017,
        "mrr": 0.30815610885620115,
        "median_rank": 7.1,
        "mean_rank": 17.823500061035155,
        "mean_pair_cosine": 0.21789852827787398,
        "chance_recall@1": 0.004999999999999999
      },
      "20": {
        "recall@1": 0.22000000029802322,
        "recall@5": 0.5149999916553497,
        "recall@10": 0.6795000076293946,
        "mrr": 0.36151530146598815,
        "median_rank": 5.0,
        "mean_rank": 12.648999977111817,
        "mean_pair_cosine": 0.2441440537571907,
        "chance_recall@1": 0.004999999999999999
      },
      "40": {
        "recall@1": 0.2564999982714653,
        "recall@5": 0.5545000016689301,
        "recall@10": 0.7195000112056732,
        "mrr": 0.3976594477891922,
        "median_rank": 4.3,
        "mean_rank": 10.936499881744385,
        "mean_pair_cosine": 0.2581452578306198,
        "chance_recall@1": 0.004999999999999999
      }
    }
  },
  "best_val_score": 0.13363079726696014
}
```

### Metric File: `/home/nik/codes/projects/nuro_vision_new/incoming/results/results/step4_architectures/gnn_conformer_s42/test_metrics.json`
```json
{
  "run_name": "gnn_conformer_s42",
  "best_epoch": 42,
  "metrics": {
    "n_trials": 16224.0,
    "n_images": 200.0,
    "trial_e2i_recall@1": 0.05343934893608093,
    "trial_e2i_recall@5": 0.17757642269134521,
    "trial_e2i_recall@10": 0.27853795886039734,
    "trial_e2i_mrr": 0.12991923093795776,
    "trial_e2i_median_rank": 28.0,
    "trial_e2i_mean_rank": 46.016517639160156,
    "trial_e2i_mean_pair_cosine": 0.1206306740641594,
    "trial_e2i_chance_recall@1": 0.005,
    "e2i_recall@1": 0.2199999988079071,
    "e2i_recall@5": 0.5450000166893005,
    "e2i_recall@10": 0.675000011920929,
    "e2i_mrr": 0.36956870555877686,
    "e2i_median_rank": 5.0,
    "e2i_mean_rank": 11.930000305175781,
    "e2i_mean_pair_cosine": 0.29683688282966614,
    "e2i_chance_recall@1": 0.005,
    "i2e_recall@1": 0.4350000023841858,
    "i2e_recall@5": 0.7250000238418579,
    "i2e_recall@10": 0.8450000286102295,
    "i2e_mrr": 0.569082498550415,
    "i2e_median_rank": 2.0,
    "i2e_mean_rank": 6.585000038146973,
    "i2e_mean_pair_cosine": 0.29683688282966614,
    "i2e_chance_recall@1": 0.005
  },
  "signal_averaged": {
    "n_images": 200,
    "min_repeats": 80,
    "all_repeats": {
      "recall@1": 0.27000001072883606,
      "recall@5": 0.5600000023841858,
      "recall@10": 0.7200000286102295,
      "mrr": 0.4146054983139038,
      "median_rank": 4.0,
      "mean_rank": 10.239999771118164,
      "mean_pair_cosine": 0.26420924067497253,
      "chance_recall@1": 0.005
    },
    "curve": {
      "1": {
        "recall@1": 0.04249999970197678,
        "recall@5": 0.15700000151991844,
        "recall@10": 0.26550000011920927,
        "mrr": 0.11568930074572563,
        "median_rank": 29.5,
        "mean_rank": 46.961499786376955,
        "mean_pair_cosine": 0.11625932008028031,
        "chance_recall@1": 0.004999999999999999
      },
      "2": {
        "recall@1": 0.08550000078976154,
        "recall@5": 0.2405000001192093,
        "recall@10": 0.36850000321865084,
        "mrr": 0.17566974312067032,
        "median_rank": 18.6,
        "mean_rank": 35.27400016784668,
        "mean_pair_cosine": 0.14884811341762544,
        "chance_recall@1": 0.004999999999999999
      },
      "5": {
        "recall@1": 0.14050000086426734,
        "recall@5": 0.35850000381469727,
        "recall@10": 0.4990000069141388,
        "mrr": 0.2535275503993034,
        "median_rank": 10.7,
        "mean_rank": 23.7689998626709,
        "mean_pair_cosine": 0.19229989349842072,
        "chance_recall@1": 0.004999999999999999
      },
      "10": {
        "recall@1": 0.17000000178813934,
        "recall@5": 0.4355000019073486,
        "recall@10": 0.5820000052452088,
        "mrr": 0.3013340175151825,
        "median_rank": 7.4,
        "mean_rank": 17.73350009918213,
        "mean_pair_cosine": 0.21813935339450835,
        "chance_recall@1": 0.004999999999999999
      },
      "20": {
        "recall@1": 0.2125,
        "recall@5": 0.5034999907016754,
        "recall@10": 0.6490000069141388,
        "mrr": 0.3526353001594543,
        "median_rank": 5.4,
        "mean_rank": 13.165000057220459,
        "mean_pair_cosine": 0.24111705720424653,
        "chance_recall@1": 0.004999999999999999
      },
      "40": {
        "recall@1": 0.2564999952912331,
        "recall@5": 0.5480000019073487,
        "recall@10": 0.7010000050067902,
        "mrr": 0.39860137104988097,
        "median_rank": 4.2,
        "mean_rank": 11.357999897003173,
        "mean_pair_cosine": 0.2562009751796722,
        "chance_recall@1": 0.004999999999999999
      }
    }
  },
  "best_val_score": 0.12489745020866394
}
```

### Metric File: `/home/nik/codes/projects/nuro_vision_new/repo/artifacts/test_metrics_signal_averaged.json`
```json
{
  "run_name": "conformer_20260926_202431",
  "switches": {
    "USE_MVNN": true,
    "TRAIN_AVG_PROB": 0.5,
    "TRAIN_AVG_MAX_K": 4,
    "LABEL_SMOOTHING": 0.1,
    "SPATIAL_DEPTHWISE": true
  },
  "all_repeats": {
    "recall@1": 0.1599999964237213,
    "recall@5": 0.429999977350235,
    "recall@10": 0.5999999642372131,
    "mrr": 0.2978580892086029,
    "median_rank": 6.0,
    "mean_rank": 18.114999771118164,
    "mean_pair_cosine": 0.2644769847393036,
    "chance_recall@1": 0.005
  },
  "curve": {
    "1": {
      "recall@1": 0.03200000002980232,
      "recall@5": 0.14299999475479125,
      "recall@10": 0.24799999594688416,
      "mrr": 0.10408466309309006,
      "median_rank": 34.2,
      "mean_rank": 50.84199829101563,
      "mean_pair_cosine": 0.19385352432727815,
      "chance_recall@1": 0.005
    },
    "2": {
      "recall@1": 0.05399999842047691,
      "recall@5": 0.1689999967813492,
      "recall@10": 0.2759999930858612,
      "mrr": 0.1292777255177498,
      "median_rank": 27.0,
      "mean_rank": 43.204000091552736,
      "mean_pair_cosine": 0.2000389039516449,
      "chance_recall@1": 0.005
    },
    "5": {
      "recall@1": 0.09699999690055847,
      "recall@5": 0.2639999955892563,
      "recall@10": 0.4060000002384186,
      "mrr": 0.19386335611343383,
      "median_rank": 15.4,
      "mean_rank": 30.756998825073243,
      "mean_pair_cosine": 0.2275150567293167,
      "chance_recall@1": 0.005
    },
    "10": {
      "recall@1": 0.11999999582767487,
      "recall@5": 0.33399999141693115,
      "recall@10": 0.4909999847412109,
      "mrr": 0.23171809315681458,
      "median_rank": 11.0,
      "mean_rank": 23.873999786376952,
      "mean_pair_cosine": 0.24387094676494597,
      "chance_recall@1": 0.005
    },
    "20": {
      "recall@1": 0.13599999547004699,
      "recall@5": 0.382999986410141,
      "recall@10": 0.5449999928474426,
      "mrr": 0.26170040369033815,
      "median_rank": 8.8,
      "mean_rank": 20.139999389648438,
      "mean_pair_cosine": 0.25699048638343813,
      "chance_recall@1": 0.005
    },
    "40": {
      "recall@1": 0.15299999415874482,
      "recall@5": 0.4029999911785126,
      "recall@10": 0.5879999756813049,
      "mrr": 0.2842169046401978,
      "median_rank": 7.6,
      "mean_rank": 18.753999328613283,
      "mean_pair_cosine": 0.26068312525749204,
      "chance_recall@1": 0.005
    }
  }
}
```

### Metric File: `/home/nik/codes/projects/nuro_vision_new/repo_master/artifacts/test_metrics_signal_averaged.json`
```json
{
  "run_name": "b32q_linear_head_s42",
  "epoch": 29,
  "n_images": 200,
  "min_repeats": 80,
  "switches": {
    "USE_MVNN": true,
    "TRAIN_AVG_PROB": 0.5,
    "TRAIN_AVG_MAX_K": 4,
    "LABEL_SMOOTHING": 0.1,
    "SPATIAL_DEPTHWISE": true,
    "AUGMENT_EEG": true,
    "LEARNABLE_TEMPERATURE": false
  },
  "all_repeats": {
    "recall@1": 0.25999999046325684,
    "recall@5": 0.5799999833106995,
    "recall@10": 0.75,
    "mrr": 0.4132196307182312,
    "median_rank": 4.0,
    "mean_rank": 9.994999885559082,
    "mean_pair_cosine": 0.26675689220428467,
    "chance_recall@1": 0.005
  },
  "curve": {
    "1": {
      "recall@1": 0.041999999433755875,
      "recall@5": 0.15949999913573265,
      "recall@10": 0.24349999874830247,
      "mrr": 0.11516360342502593,
      "median_rank": 32.4,
      "mean_rank": 49.19549980163574,
      "mean_pair_cosine": 0.11592264473438263,
      "chance_recall@1": 0.004999999999999999
    },
    "2": {
      "recall@1": 0.07500000037252903,
      "recall@5": 0.21400000005960465,
      "recall@10": 0.3280000016093254,
      "mrr": 0.15958943143486976,
      "median_rank": 21.1,
      "mean_rank": 37.56349983215332,
      "mean_pair_cosine": 0.1440140798687935,
      "chance_recall@1": 0.004999999999999999
    },
    "5": {
      "recall@1": 0.13800000101327897,
      "recall@5": 0.34550000429153443,
      "recall@10": 0.4955000013113022,
      "mrr": 0.24909763038158417,
      "median_rank": 10.5,
      "mean_rank": 23.823999977111818,
      "mean_pair_cosine": 0.19012994468212127,
      "chance_recall@1": 0.004999999999999999
    },
    "10": {
      "recall@1": 0.17949999868869781,
      "recall@5": 0.4314999967813492,
      "recall@10": 0.5870000064373017,
      "mrr": 0.30815610885620115,
      "median_rank": 7.1,
      "mean_rank": 17.823500061035155,
      "mean_pair_cosine": 0.21789852827787398,
      "chance_recall@1": 0.004999999999999999
    },
    "20": {
      "recall@1": 0.22000000029802322,
      "recall@5": 0.5149999916553497,
      "recall@10": 0.6795000076293946,
      "mrr": 0.36151530146598815,
      "median_rank": 5.0,
      "mean_rank": 12.648999977111817,
      "mean_pair_cosine": 0.2441440537571907,
      "chance_recall@1": 0.004999999999999999
    },
    "40": {
      "recall@1": 0.2564999982714653,
      "recall@5": 0.5545000016689301,
      "recall@10": 0.7195000112056732,
      "mrr": 0.3976594477891922,
      "median_rank": 4.3,
      "mean_rank": 10.936499881744385,
      "mean_pair_cosine": 0.2581452578306198,
      "chance_recall@1": 0.004999999999999999
    }
  }
}
```

### Metric File: `/home/nik/codes/projects/nuro_vision_new/repo_master/artifacts_backup_original/test_metrics_signal_averaged.json`
```json
{
  "run_name": "conformer_20260926_202431",
  "switches": {
    "USE_MVNN": true,
    "TRAIN_AVG_PROB": 0.5,
    "TRAIN_AVG_MAX_K": 4,
    "LABEL_SMOOTHING": 0.1,
    "SPATIAL_DEPTHWISE": true
  },
  "all_repeats": {
    "recall@1": 0.1599999964237213,
    "recall@5": 0.429999977350235,
    "recall@10": 0.5999999642372131,
    "mrr": 0.2978580892086029,
    "median_rank": 6.0,
    "mean_rank": 18.114999771118164,
    "mean_pair_cosine": 0.2644769847393036,
    "chance_recall@1": 0.005
  },
  "curve": {
    "1": {
      "recall@1": 0.03200000002980232,
      "recall@5": 0.14299999475479125,
      "recall@10": 0.24799999594688416,
      "mrr": 0.10408466309309006,
      "median_rank": 34.2,
      "mean_rank": 50.84199829101563,
      "mean_pair_cosine": 0.19385352432727815,
      "chance_recall@1": 0.005
    },
    "2": {
      "recall@1": 0.05399999842047691,
      "recall@5": 0.1689999967813492,
      "recall@10": 0.2759999930858612,
      "mrr": 0.1292777255177498,
      "median_rank": 27.0,
      "mean_rank": 43.204000091552736,
      "mean_pair_cosine": 0.2000389039516449,
      "chance_recall@1": 0.005
    },
    "5": {
      "recall@1": 0.09699999690055847,
      "recall@5": 0.2639999955892563,
      "recall@10": 0.4060000002384186,
      "mrr": 0.19386335611343383,
      "median_rank": 15.4,
      "mean_rank": 30.756998825073243,
      "mean_pair_cosine": 0.2275150567293167,
      "chance_recall@1": 0.005
    },
    "10": {
      "recall@1": 0.11999999582767487,
      "recall@5": 0.33399999141693115,
      "recall@10": 0.4909999847412109,
      "mrr": 0.23171809315681458,
      "median_rank": 11.0,
      "mean_rank": 23.873999786376952,
      "mean_pair_cosine": 0.24387094676494597,
      "chance_recall@1": 0.005
    },
    "20": {
      "recall@1": 0.13599999547004699,
      "recall@5": 0.382999986410141,
      "recall@10": 0.5449999928474426,
      "mrr": 0.26170040369033815,
      "median_rank": 8.8,
      "mean_rank": 20.139999389648438,
      "mean_pair_cosine": 0.25699048638343813,
      "chance_recall@1": 0.005
    },
    "40": {
      "recall@1": 0.15299999415874482,
      "recall@5": 0.4029999911785126,
      "recall@10": 0.5879999756813049,
      "mrr": 0.2842169046401978,
      "median_rank": 7.6,
      "mean_rank": 18.753999328613283,
      "mean_pair_cosine": 0.26068312525749204,
      "chance_recall@1": 0.005
    }
  }
}
```

### Metric File: `/home/nik/codes/projects/nuro_vision_new/repo_master/artifacts_backup_repro22/test_metrics_signal_averaged.json`
```json
{
  "run_name": "repro_s42",
  "epoch": 15,
  "n_images": 200,
  "min_repeats": 80,
  "switches": {
    "USE_MVNN": true,
    "TRAIN_AVG_PROB": 0.5,
    "TRAIN_AVG_MAX_K": 4,
    "LABEL_SMOOTHING": 0.1,
    "SPATIAL_DEPTHWISE": true,
    "AUGMENT_EEG": true,
    "LEARNABLE_TEMPERATURE": false
  },
  "all_repeats": {
    "recall@1": 0.2199999988079071,
    "recall@5": 0.46000000834465027,
    "recall@10": 0.5649999976158142,
    "mrr": 0.34097668528556824,
    "median_rank": 7.0,
    "mean_rank": 17.96500015258789,
    "mean_pair_cosine": 0.25904005765914917,
    "chance_recall@1": 0.005
  },
  "curve": {
    "1": {
      "recall@1": 0.036499999929219484,
      "recall@5": 0.1285000003874302,
      "recall@10": 0.2185000002384186,
      "mrr": 0.10108562856912613,
      "median_rank": 36.5,
      "mean_rank": 53.3185001373291,
      "mean_pair_cosine": 0.1424427017569542,
      "chance_recall@1": 0.004999999999999999
    },
    "2": {
      "recall@1": 0.05600000023841858,
      "recall@5": 0.18049999922513962,
      "recall@10": 0.2924999952316284,
      "mrr": 0.13393643572926522,
      "median_rank": 26.2,
      "mean_rank": 42.1004997253418,
      "mean_pair_cosine": 0.16663891226053237,
      "chance_recall@1": 0.004999999999999999
    },
    "5": {
      "recall@1": 0.09949999898672104,
      "recall@5": 0.2844999998807907,
      "recall@10": 0.41250000298023226,
      "mrr": 0.20205684006214142,
      "median_rank": 16.0,
      "mean_rank": 30.42899971008301,
      "mean_pair_cosine": 0.20447459518909455,
      "chance_recall@1": 0.004999999999999999
    },
    "10": {
      "recall@1": 0.1445000022649765,
      "recall@5": 0.35800000429153445,
      "recall@10": 0.4959999918937683,
      "mrr": 0.25672490894794464,
      "median_rank": 10.8,
      "mean_rank": 24.341999816894532,
      "mean_pair_cosine": 0.22810910493135453,
      "chance_recall@1": 0.004999999999999999
    },
    "20": {
      "recall@1": 0.17150000035762786,
      "recall@5": 0.4074999988079071,
      "recall@10": 0.5234999895095825,
      "mrr": 0.2900617063045502,
      "median_rank": 9.3,
      "mean_rank": 20.752999687194823,
      "mean_pair_cosine": 0.24377808421850206,
      "chance_recall@1": 0.004999999999999999
    },
    "40": {
      "recall@1": 0.1840000033378601,
      "recall@5": 0.4284999996423721,
      "recall@10": 0.5510000050067901,
      "mrr": 0.3103340208530426,
      "median_rank": 8.0,
      "mean_rank": 19.102999687194824,
      "mean_pair_cosine": 0.2531277060508728,
      "chance_recall@1": 0.004999999999999999
    }
  }
}
```

## 4. Configuration Audit (`phase1_repro.yaml` & `step4_architectures.yaml`)


### `configs/phase1_repro.yaml`
```yaml
# Reproduction recipe for artifacts/best.pt (conformer_20260926_202431, sub-01, best epoch 14).
#
# Model / optimiser values below are copied from the config stored *inside* best.pt.
# The switches marked (*) come from test_metrics_signal_averaged.json; their exact semantics
# lived in the Kaggle notebook, which is not in the repo, so they are reimplemented here
# (see src/training/train_alignment.py). Expect close-to, not bit-identical, numbers.
#
#   python scripts/build_epochs.py   --config configs/phase1_repro.yaml     # all sessions of sub-01
#   python scripts/cache_features.py --config configs/phase1_repro.yaml
#   python -m src.training.train_alignment --config configs/phase1_repro.yaml --run-name repro_s42
#   python scripts/evaluate.py --checkpoint checkpoints/repro_s42/best.pt --config configs/phase1_repro.yaml

dataset:
  # Windows paths use forward slashes. bids_root is the folder that CONTAINS sub-01/ses-0X/eeg
  # (C:/things_eeg2/sub-01/sub-01/ses-01/eeg on this machine).
  bids_root: "C:/things_eeg2/sub-01"
  stimuli_dir: "C:/things_eeg2/sub-01/stimuli"
  stimuli_tsv: "C:/things_eeg2/sub-01/stimuli/stimuli.tsv"
  training_zip: "C:/things_eeg2/sub-01/stimuli/training_images.zip"   # optional; used only if present
  training_images_dir: "C:/things_eeg2/sub-01/stimuli/training_images_full"
  test_images_dir: "C:/things_eeg2/sub-01/stimuli/test_images"        # if absent, images are found by file name under stimuli_dir
  processed_dir: "data/processed"
  embeddings_dir: "data/embeddings"
  splits_dir: "data/splits"
  subject: "sub-01"
  session: null                   # null -> use every processed session (ses-01..ses-04)
  subjects: ["sub-01"]
  sessions: null

preprocessing:
  original_sfreq: 1000.0
  target_sfreq: 250.0
  filter_low: 0.5
  filter_high: 40.0
  notch_freq: 50.0
  epoch_start: -0.1
  epoch_end: 0.8
  baseline_start: -0.1
  baseline_end: 0.0
  normalization: "trial_zscore"   # kept to match best.pt (Step 1 tests "none")
  expected_channels: 63
  mvnn:                           # (*) USE_MVNN
    enabled: true
    shrinkage: "auto"
    max_epochs_per_session: 3000

vision:
  dinov2_model: "dinov2_vits14"
  clip_model: "ViT-B-32"
  # NOTE: OpenAI CLIP weights were trained with QuickGELU. "ViT-B-32" + "openai" runs them with plain
  # GELU (open_clip warns "QuickGELU mismatch"), so features differ slightly from the real model.
  # Kept for compatibility with artifacts/best.pt and the cached features; use "ViT-B-32-quickgelu"
  # whenever features are re-cached (Step 2), then retrain.
  clip_pretrained: "openai"
  dinov2_dim: 384
  clip_dim: 512
  fused_dim: 896
  image_embed_dim: 512
  cache_batch_size: 32

eeg_model:
  encoder_type: "conformer"
  in_channels: 63
  in_samples: 225
  eeg_rep_dim: 512
  eeg_embed_dim: 512
  temporal_filters: 16
  temporal_kernel_size: 32
  spatial_depth: 2
  separable_filters: 32
  separable_kernel_size: 16
  dropout: 0.25
  conformer:
    d_model: 256
    depth: 4
    num_heads: 8
    ff_mult: 4
    dropout: 0.4
    temporal_filters: 40
    temporal_kernel: 25
    pool_kernel: 25
    pool_stride: 5
    depthwise_spatial: true       # (*) SPATIAL_DEPTHWISE
  gnn:
    conv_type: "gatv2"
    knn: 6
    node_dim: 16
    layers: 2
    heads: 4
    temporal_kernel: 25
    pool_kernel: 15
    pool_stride: 5
    electrodes_tsv: null

training:
  batch_size: 256
  learning_rate: 1.0e-4
  weight_decay: 0.003
  epochs: 60
  temperature: 0.07
  symmetric_loss: true
  patience: 15
  checkpoint_dir: "checkpoints"
  num_workers: 2
  device: "cpu"
  device_auto: true
  mixed_precision: true
  val_fraction: 0.05
  val_split: image                # image | concept. "concept" holds out whole THINGS concepts, matching the
                                  # zero-shot test set (recommended; "image" kept for comparability with Step 0/1)
  monitor: "e2i_mrr"
  grad_clip: 1.0
  run_name: null
  warmup_epochs: 4
  label_smoothing: 0.1            # (*) LABEL_SMOOTHING
  learnable_temperature: false    # best.pt used a fixed T=0.07
  ema_decay: 0.0                  # >0 (e.g. 0.999): validate / save an EMA of the weights
  train_avg_prob: 0.5             # (*) TRAIN_AVG_PROB
  train_avg_max_k: 4              # (*) TRAIN_AVG_MAX_K
  augment_eeg: true
  augment_noise_std: 0.015
  augment_max_shift: 12
  augment_channel_drop_p: 0.2
  augment_channel_drop_frac: 0.1  # not stored in best.pt - assumed

subject_adversarial:
  enabled: false
  weight: 0.1
  lambda_max: 1.0

retrieval:
  top_k: [1, 5, 10]
  similarity_metric: "cosine"
  results_dir: "results"
  k_curve: [1, 2, 5, 10, 20, 40]
  n_draws: 10

seed: 42

```

### `configs/ablations/step4_architectures.yaml`
```yaml
# Step 4 - EEG encoder architectures on the final recipe.
#
# Recipe = Step 3b's leading candidate: CLIP B/32 (QuickGELU) + DINOv2-S features, linear image head,
# stronger augmentation, encoder dropout 0.5, concept-level validation.
# (If Step 3b's third seed changes the winner, only `common` below needs updating.)
#
# Kaggle: kaggle/neurovision_study.ipynb with STUDY = "configs/ablations/step4_architectures.yaml".
# Attach the Step 3 / 3b output (has emb/b32q). Internet ON: the GNN needs torch_geometric + mne installed.

study: step4_architectures
base_config: configs/phase1_repro.yaml
reference: conformer
seeds: [42, 43, 44]
cache_root: data/emb
requires: [torch_geometric, mne]   # installed by the Kaggle notebook if missing

caches:
  b32q: {clip_model: ViT-B-32, clip_pretrained: openai, quickgelu: true}

common:
  dataset.processed_dir: data/processed_wide
  dataset.embeddings_dir: "@cache:b32q"
  vision.image_head: linear
  training.val_split: concept
  training.augment_noise_std: 0.05
  training.augment_max_shift: 25
  training.augment_channel_drop_p: 0.5
  eeg_model.conformer.dropout: 0.5
  preprocessing.view: {tmin: -0.1, tmax: 0.8, channels: all, normalization: trial_zscore}

variants:
  - name: conformer                # current encoder: temporal + depthwise-spatial conv, 4 transformer layers
    overrides: {}

  - name: eegnet                   # compact CNN (~30 k params), same optimiser settings
    overrides:
      eeg_model.encoder_type: eegnet

  - name: eegnet_lr1e-3            # EEGNet usually trains at a higher LR (it was stable at 1e-3 in the tests)
    overrides:
      eeg_model.encoder_type: eegnet
      training.learning_rate: 1.0e-3

  - name: gnn_conformer            # graph attention over the electrode layout, then the same transformer
    overrides:
      eeg_model.encoder_type: gnn_conformer

```

## 5. Local Environment Check

- **Python:** `3.12.3`
- **PyTorch:** `2.15.0+cpu`
- **CUDA Available:** `False`
