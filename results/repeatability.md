Run-to-run repeatability: the same checkpoints evaluated twice (the GPU physics is not bit-reproducible).

| critic | seed | dataset | condition | episodes | success run 1 | run 2 | episodes whose outcome differs | median |Δ time to stand| [s] |
|---|---|---|---|---|---|---|---|---|
| priv | 0 | test | delay_2 | 400 | 0.998 | 0.993 | 4 | 0.060 |
| priv | 0 | test | friction_0.15 † | 400 | 0.815 | 0.830 | 102 | 0.710 |
| priv | 0 | test | mass_12kg † | 400 | 0.007 | 0.007 | 0 | 0.000 |
| priv | 1 | test | delay_2 | 400 | 1.000 | 1.000 | 0 | 0.120 |
| priv | 1 | test | friction_0.15 † | 400 | 0.940 | 0.953 | 43 | 1.040 |
| priv | 1 | test | mass_12kg † | 400 | 0.865 | 0.858 | 25 | 0.400 |
| priv | 2 | test | delay_2 | 400 | 0.850 | 0.863 | 79 | 0.200 |
| priv | 2 | test | friction_0.15 † | 400 | 0.985 | 0.990 | 10 | 0.680 |
| priv | 2 | test | mass_12kg † | 400 | 0.087 | 0.100 | 31 | 0.330 |
| sym | 0 | test | delay_2 | 400 | 0.998 | 1.000 | 1 | 0.080 |
| sym | 0 | test | friction_0.15 † | 400 | 0.935 | 0.915 | 48 | 1.000 |
| sym | 0 | test | mass_12kg † | 400 | 0.555 | 0.547 | 133 | 0.210 |
| sym | 1 | test | delay_2 | 400 | 1.000 | 1.000 | 0 | 0.140 |
| sym | 1 | test | friction_0.15 † | 400 | 0.945 | 0.930 | 48 | 1.020 |
| sym | 1 | test | mass_12kg † | 400 | 0.497 | 0.555 | 93 | 0.320 |
| sym | 2 | test | delay_2 | 400 | 0.985 | 0.990 | 10 | 0.160 |
| sym | 2 | test | friction_0.15 † | 400 | 0.738 | 0.695 | 155 | 1.200 |
| sym | 2 | test | mass_12kg † | 400 | 0.780 | 0.770 | 58 | 0.260 |
