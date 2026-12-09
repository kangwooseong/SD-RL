## coco_caption (10 prompts)
  T1 base  verify R2 0.925 MAE 0.62 ms | draft R2 0.9996 MAE 0.037 ms | verify w {"one": 20.3015, "size": 0.1991, "ctx_k": 2.8472} ms
  T1 ntok  verify R2 0.925 MAE 0.62 ms | draft R2 0.9996 MAE 0.037 ms | verify w {"one": 20.2612, "size": 0.199, "ctx_k": 2.848, "ntok": 0.0124} ms
  T1 ext   verify R2 0.925 MAE 0.62 ms | draft R2 0.9996 MAE 0.037 ms | verify w {"one": 20.2522, "size": 0.2072, "ctx_k": 2.8424, "ntok": 0.0062, "leaves": -0.0117} ms
  T1 ext2  verify R2 0.925 MAE 0.62 ms | draft R2 0.9996 MAE 0.037 ms | verify w {"one": 20.157, "size": 0.2074, "ctx_k": 2.8426, "ntok": 0.035, "leaves": -0.0066, "leaves_x_ntok": -0.0017} ms
  T0 base  verify R2 0.937 MAE 0.40 ms | draft R2 0.9996 MAE 0.030 ms | verify w {"one": 19.9553, "size": 0.1824, "ctx_k": 2.9544} ms
  T0 ntok  verify R2 0.940 MAE 0.38 ms | draft R2 0.9996 MAE 0.030 ms | verify w {"one": 20.1823, "size": 0.1807, "ctx_k": 2.9079, "ntok": -0.0202} ms
  T0 ext   verify R2 0.939 MAE 0.38 ms | draft R2 0.9996 MAE 0.030 ms | verify w {"one": 20.1058, "size": 0.1724, "ctx_k": 2.9343, "ntok": -0.0088, "leaves": 0.0134} ms
  T0 ext2  verify R2 0.943 MAE 0.36 ms | draft R2 0.9996 MAE 0.030 ms | verify w {"one": 19.7888, "size": 0.1734, "ctx_k": 2.9432, "ntok": 0.0733, "leaves": 0.0299, "leaves_x_ntok": -0.0054} ms
  T1 - T0 median verify ms by total_token-1: 9: +0.21, 19: +0.28, 29: +0.44, 39: +0.75, 49: +0.47, 59: +1.23
  T1_default_3x30: {"cycles": 667, "verify_ms_mean": 32.229, "draft_ms_mean": 7.061, "accepted_mean": 2.577, "leaves_mean": 15.714}
  T0_default_3x30: {"cycles": 508, "verify_ms_mean": 31.891, "draft_ms_mean": 7.06, "accepted_mean": 3.344, "leaves_mean": 15.411}
  11-23 T=0 model on GPU-4 T=0 cycles: {'verify_mean_error_pct': -2.0158095131601494, 'draft_mean_error_pct': -1.2756573724668874}
## sqa (10 prompts)
  T1 base  verify R2 0.922 MAE 0.50 ms | draft R2 0.9997 MAE 0.032 ms | verify w {"one": 22.0272, "size": 0.1522, "ctx_k": 2.6257} ms
  T1 ntok  verify R2 0.922 MAE 0.50 ms | draft R2 0.9997 MAE 0.032 ms | verify w {"one": 22.0239, "size": 0.1521, "ctx_k": 2.6255, "ntok": 0.0014} ms
  T1 ext   verify R2 0.921 MAE 0.51 ms | draft R2 0.9997 MAE 0.032 ms | verify w {"one": 21.9834, "size": 0.1582, "ctx_k": 2.6367, "ntok": -0.0024, "leaves": -0.0083} ms
  T1 ext2  verify R2 0.921 MAE 0.51 ms | draft R2 0.9997 MAE 0.032 ms | verify w {"one": 22.0062, "size": 0.1583, "ctx_k": 2.6365, "ntok": -0.0106, "leaves": -0.0096, "leaves_x_ntok": 0.0005} ms
  T0 base  verify R2 0.927 MAE 0.40 ms | draft R2 0.9996 MAE 0.030 ms | verify w {"one": 21.7475, "size": 0.1322, "ctx_k": 2.807} ms
  T0 ntok  verify R2 0.926 MAE 0.42 ms | draft R2 0.9996 MAE 0.030 ms | verify w {"one": 21.7247, "size": 0.1354, "ctx_k": 2.8832, "ntok": -0.0493} ms
  T0 ext   verify R2 0.933 MAE 0.37 ms | draft R2 0.9997 MAE 0.030 ms | verify w {"one": 21.9133, "size": 0.1127, "ctx_k": 2.8352, "ntok": -0.0362, "leaves": 0.0285} ms
  T0 ext2  verify R2 0.929 MAE 0.41 ms | draft R2 0.9997 MAE 0.030 ms | verify w {"one": 22.2416, "size": 0.127, "ctx_k": 2.8684, "ntok": -0.1967, "leaves": -0.0153, "leaves_x_ntok": 0.0087} ms
  T1 - T0 median verify ms by total_token-1: 9: +0.32, 19: +0.44, 29: +0.63, 39: +0.37, 49: +1.04, 59: +1.16
  T1_default_3x30: {"cycles": 361, "verify_ms_mean": 30.485, "draft_ms_mean": 7.063, "accepted_mean": 2.047, "leaves_mean": 16.388}
  T0_default_3x30: {"cycles": 191, "verify_ms_mean": 29.57, "draft_ms_mean": 7.044, "accepted_mean": 2.654, "leaves_mean": 16.157}
  11-23 T=0 model on GPU-4 T=0 cycles: {'verify_mean_error_pct': -2.107280028793701, 'draft_mean_error_pct': -1.6237641961871385}
## textvqa (10 prompts)
  T1 base  verify R2 0.942 MAE 0.61 ms | draft R2 0.9993 MAE 0.047 ms | verify w {"one": 20.5647, "size": 0.2214, "ctx_k": 2.4676} ms
  T1 ntok  verify R2 0.942 MAE 0.61 ms | draft R2 0.9993 MAE 0.047 ms | verify w {"one": 20.5686, "size": 0.2214, "ctx_k": 2.4673, "ntok": -0.0012} ms
  T1 ext   verify R2 0.942 MAE 0.60 ms | draft R2 0.9993 MAE 0.047 ms | verify w {"one": 20.6247, "size": 0.2121, "ctx_k": 2.4558, "ntok": 0.003, "leaves": 0.0134} ms
  T1 ext2  verify R2 0.942 MAE 0.60 ms | draft R2 0.9993 MAE 0.047 ms | verify w {"one": 20.4704, "size": 0.2123, "ctx_k": 2.4506, "ntok": 0.0697, "leaves": 0.022, "leaves_x_ntok": -0.0035} ms
  T0 base  verify R2 0.946 MAE 0.43 ms | draft R2 0.9989 MAE 0.049 ms | verify w {"one": 21.7018, "size": 0.1993, "ctx_k": 2.0584} ms
  T0 ntok  verify R2 0.946 MAE 0.43 ms | draft R2 0.9989 MAE 0.049 ms | verify w {"one": 21.6824, "size": 0.1998, "ctx_k": 2.0794, "ntok": -0.0123} ms
  T0 ext   verify R2 0.946 MAE 0.43 ms | draft R2 0.9989 MAE 0.050 ms | verify w {"one": 21.7063, "size": 0.1988, "ctx_k": 2.0726, "ntok": -0.0112, "leaves": 0.001} ms
  T0 ext2  verify R2 0.947 MAE 0.42 ms | draft R2 0.9989 MAE 0.050 ms | verify w {"one": 21.8588, "size": 0.1972, "ctx_k": 2.0774, "ntok": -0.052, "leaves": -0.0058, "leaves_x_ntok": 0.0023} ms
  T1 - T0 median verify ms by total_token-1: 9: +0.25, 19: +0.40, 29: +0.63, 39: +0.95, 49: +0.86, 59: +1.16
  T1_default_3x30: {"cycles": 1623, "verify_ms_mean": 33.356, "draft_ms_mean": 7.098, "accepted_mean": 1.728, "leaves_mean": 16.436}
  T0_default_3x30: {"cycles": 1081, "verify_ms_mean": 32.803, "draft_ms_mean": 7.111, "accepted_mean": 2.937, "leaves_mean": 16.141}
  11-23 T=0 model on GPU-4 T=0 cycles: {'verify_mean_error_pct': -2.3495805870140107, 'draft_mean_error_pct': -1.773948174618678}
## docvqa (10 prompts)
  T1 base  verify R2 0.938 MAE 0.56 ms | draft R2 0.9992 MAE 0.047 ms | verify w {"one": 20.8405, "size": 0.2233, "ctx_k": 2.3316} ms
  T1 ntok  verify R2 0.938 MAE 0.56 ms | draft R2 0.9992 MAE 0.047 ms | verify w {"one": 20.7673, "size": 0.2232, "ctx_k": 2.3398, "ntok": 0.0188} ms
  T1 ext   verify R2 0.938 MAE 0.56 ms | draft R2 0.9992 MAE 0.047 ms | verify w {"one": 20.8104, "size": 0.2201, "ctx_k": 2.3305, "ntok": 0.0192, "leaves": 0.004} ms
  T1 ext2  verify R2 0.938 MAE 0.56 ms | draft R2 0.9992 MAE 0.047 ms | verify w {"one": 20.8341, "size": 0.2205, "ctx_k": 2.3432, "ntok": -0.0047, "leaves": 0.0002, "leaves_x_ntok": 0.0013} ms
  T0 base  verify R2 0.941 MAE 0.44 ms | draft R2 0.9989 MAE 0.052 ms | verify w {"one": 20.2651, "size": 0.2035, "ctx_k": 2.5303} ms
  T0 ntok  verify R2 0.943 MAE 0.42 ms | draft R2 0.9989 MAE 0.052 ms | verify w {"one": 20.3876, "size": 0.2022, "ctx_k": 2.5197, "ntok": -0.0188} ms
  T0 ext   verify R2 0.944 MAE 0.41 ms | draft R2 0.9989 MAE 0.052 ms | verify w {"one": 20.3762, "size": 0.1883, "ctx_k": 2.5411, "ntok": -0.012, "leaves": 0.019} ms
  T0 ext2  verify R2 0.945 MAE 0.41 ms | draft R2 0.9989 MAE 0.052 ms | verify w {"one": 20.394, "size": 0.1884, "ctx_k": 2.5323, "ntok": -0.0098, "leaves": 0.0194, "leaves_x_ntok": -0.0002} ms
  T1 - T0 median verify ms by total_token-1: 9: +0.20, 19: +0.37, 29: +0.44, 39: +0.48, 49: +1.34, 59: +1.22
  T1_default_3x30: {"cycles": 1396, "verify_ms_mean": 33.443, "draft_ms_mean": 7.116, "accepted_mean": 1.968, "leaves_mean": 16.319}
  T0_default_3x30: {"cycles": 831, "verify_ms_mean": 32.828, "draft_ms_mean": 7.097, "accepted_mean": 2.724, "leaves_mean": 16.575}
  11-23 T=0 model on GPU-4 T=0 cycles: {'verify_mean_error_pct': -1.4292162041009804, 'draft_mean_error_pct': -0.07265640934308593}
