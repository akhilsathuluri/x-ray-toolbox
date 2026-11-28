# Box SSO benchmarks (2026-11-28)

Analytic 10-D problems with known largest boxes (`benchmarks/box_benchmark.py`), 10 seeds each, start at the centre, 20+20 iterations, 100 samples, adaptive growth, anchor. Medians: volume relative to the largest box, mean free-dimension width, purity on 20 000 fresh samples, purity on 2 000 random vertices. Each run takes about 2 s; the whole set (360 runs) under a minute on 32 threads.

| problem | variant | volume / largest | free width | purity | vertex purity |
|---|---|---:|---:|---:|---:|
| ball | original measure | 0.914 | 0.259 | 0.984 | 0.018 |
| ball | samples + verified | 0.09 | 0.207 | 1.0 | 0.996 |
| ball | samples + vertex | 1.604 | 0.277 | 0.999 | 0.006 |
| ball | samples + vertex_all | 1.981 | 0.282 | 0.998 | 0.003 |
| ball | samples + vertex_long | 0.427 | 0.247 | 1.0 | 0.183 |
| ball | samples measure | 8.903 | 0.319 | 0.985 | 0.0 |
| band | original measure | 0.0 | 0.375 | 0.988 | 0.501 |
| band | samples + verified | 0.034 | 0.676 | 1.0 | 1.0 |
| band | samples + vertex | 0.065 | 0.717 | 0.999 | 0.746 |
| band | samples + vertex_all | 0.078 | 0.74 | 0.999 | 0.628 |
| band | samples + vertex_long | 0.051 | 0.711 | 0.999 | 0.744 |
| band | samples measure | 0.07 | 0.702 | 0.988 | 0.504 |
| cube | original measure | 0.158 | 0.502 | 1.0 | 1.0 |
| cube | samples + verified | 0.399 | 0.549 | 1.0 | 1.0 |
| cube | samples + vertex | 0.399 | 0.549 | 1.0 | 1.0 |
| cube | samples + vertex_all | 0.345 | 0.54 | 1.0 | 1.0 |
| cube | samples + vertex_long | 0.311 | 0.536 | 1.0 | 1.0 |
| cube | samples measure | 0.412 | 0.551 | 1.0 | 1.0 |
| slab | original measure | 0.0 | 0.0 | 0.069 | 0.501 |
| slab | samples + verified | 0.907 | 0.996 | 1.0 | 1.0 |
| slab | samples + vertex | 0.907 | 0.996 | 1.0 | 1.0 |
| slab | samples + vertex_all | 0.79 | 0.986 | 1.0 | 1.0 |
| slab | samples + vertex_long | 0.902 | 0.994 | 1.0 | 1.0 |
| slab | samples measure | 0.907 | 0.996 | 1.0 | 1.0 |

Findings:
- The original measure (volume x feasible fraction) fails on thin regions (slab purity 0.07, band volume 0); the sample-based measure fixes this.
- Uniform interior purity hides corner violations in many dimensions (ball vertex purity 0, band 0.5). Vertex samples in consolidation help on the band but not the ball (2^10 vertices).
- `verify_vertices` (shrink about the centre until 99% of 500 random vertices pass) certifies corners on all problems (vertex purity >= 0.996), at a volume cost where corners were violated (ball scale 0.75, band 0.95).
- Boxes are not volume-maximal with this budget (cube 0.3-0.4, band 0.03-0.08 of the largest box); free dimensions do grow (slab 0.99).
