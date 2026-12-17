# Evaluation results

64 hand-written test queries, top-5 results. `*` = drafted by us, not checked by a native speaker.

## Overall

| system   |   hit1 |   hit5 |    p5 |   mrr10 |
|:---------|-------:|-------:|------:|--------:|
| bm25     |  0.078 |  0.078 | 0.059 |   0.082 |
| param2   |  0.516 |  0.75  | 0.462 |   0.605 |

## By index

### kcc

| system   |   hit1 |   hit5 |    p5 |   mrr10 |
|:---------|-------:|-------:|------:|--------:|
| bm25     |  0.042 |  0.042 | 0.038 |   0.044 |
| param2   |  0.396 |  0.667 | 0.425 |   0.494 |

### scheme

| system   |   hit1 |   hit5 |    p5 |   mrr10 |
|:---------|-------:|-------:|------:|--------:|
| bm25     |  0.188 |  0.188 | 0.125 |   0.198 |
| param2   |  0.875 |  1     | 0.575 |   0.938 |

## By query language (Hit@5 / MRR@10)

| langgrp              |   ('hit5', 'bm25') |   ('hit5', 'param2') |   ('mrr10', 'bm25') |   ('mrr10', 'param2') |
|:---------------------|-------------------:|---------------------:|--------------------:|----------------------:|
| Bengali (unchecked)  |                0   |                0     |               0     |                 0     |
| English              |                0.4 |                1     |               0.428 |                 0.925 |
| Gujarati (unchecked) |                0   |                0.5   |               0     |                 0.5   |
| Hindi                |                0   |                0.867 |               0     |                 0.724 |
| Hinglish             |                0.1 |                0.6   |               0.1   |                 0.269 |
| Kannada (unchecked)  |                0   |                1     |               0     |                 0.667 |
| Marathi (unchecked)  |                0   |                1     |               0     |                 0.75  |
| Punjabi (unchecked)  |                0   |                0     |               0     |                 0     |
| Tamil (unchecked)    |                0   |                0.5   |               0     |                 0.5   |
| Telugu (unchecked)   |                0   |                0     |               0     |                 0.112 |

## Automatic template-answer test (English KCC questions, n=300)

Hit@5: {'param2': 0.293, 'bm25': 0.313}
