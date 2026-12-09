# APPS test evaluation (500 problems, every model in opencode)

| Run | Model | Thinking | Finished | Resolved | interview | competition | introductory | Has solution | of which from chat | Cut at output limit | Output tokens | Session time |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| qa | Qwen3-1.7B-distilled-gptoss120B-QA | False | 500 | 7.2% | 3.6% | 0.0% | 18.0% | 100.0% | 500 | 0 | 166,062 | 0.6 h |
| r | Qwen3-1.7B-distilled-gptoss120B-R | True | 500 | 12.4% | 6.6% | 1.2% | 29.3% | 94.0% | 470 | 184 | 3,481,224 | 6.7 h |
| t | Qwen3-1.7B-distilled-gptoss120B-T | False | 500 | 7.4% | 4.2% | 0.0% | 18.0% | 100.0% | 0 | 0 | 1,158,100 | 2.3 h |
| teacher | gpt-oss-120b-apps | medium | 500 | 84.4% | 85.6% | 74.7% | 92.8% | 100.0% | 78 | 0 | 2,073,267 | 5.5 h |
| baseline | Qwen3-1.7B-baseline | False | 500 | 4.2% | 0.6% | 0.0% | 12.0% | 97.8% | 300 | 0 | 1,049,911 | 5.4 h |
| coder1.5b-qa | Qwen2.5-Coder-1.5B-distilled-gptoss120B-QA | no such mode | 500 | 3.0% | 0.0% | 0.0% | 9.0% | 100.0% | 500 | 0 | 210,372 | 0.7 h |
| coder1.5b-r | Qwen2.5-Coder-1.5B-distilled-gptoss120B-R | no such mode | 500 | 1.8% | 0.0% | 0.0% | 5.4% | 100.0% | 500 | 280 | 8,634,413 | 16.3 h |
| coder1.5b-t | Qwen2.5-Coder-1.5B-distilled-gptoss120B-T | no such mode | 500 | 0.0% | 0.0% | 0.0% | 0.0% | 100.0% | 500 | 1 | 217,847 | 0.8 h |
| coder1.5b-baseline | Qwen2.5-Coder-1.5B-baseline | no such mode | 500 | 3.2% | 1.8% | 0.0% | 7.8% | 100.0% | 500 | 0 | 306,147 | 0.9 h |
| coder3b-qa | Qwen2.5-Coder-3B-distilled-gptoss120B-QA | no such mode | 500 | 8.0% | 4.2% | 0.0% | 19.8% | 100.0% | 500 | 0 | 183,026 | 0.9 h |
| coder3b-r | Qwen2.5-Coder-3B-distilled-gptoss120B-R | no such mode | 500 | 7.2% | 4.2% | 0.6% | 16.8% | 100.0% | 500 | 192 | 5,377,587 | 16.0 h |
| coder3b-t | Qwen2.5-Coder-3B-distilled-gptoss120B-T | no such mode | 500 | 0.8% | 0.0% | 0.0% | 2.4% | 100.0% | 500 | 19 | 414,412 | 1.5 h |
| coder3b-baseline | Qwen2.5-Coder-3B-baseline | no such mode | 500 | 8.2% | 4.8% | 1.2% | 18.6% | 100.0% | 500 | 0 | 318,276 | 1.3 h |
| coder7b-qa | Qwen2.5-Coder-7B-distilled-gptoss120B-QA | no such mode | 500 | 10.8% | 4.2% | 0.0% | 28.1% | 100.0% | 500 | 0 | 205,282 | 1.5 h |
| coder7b-r | Qwen2.5-Coder-7B-distilled-gptoss120B-R | no such mode | 500 | 12.0% | 6.6% | 1.2% | 28.1% | 100.0% | 500 | 186 | 4,829,597 | 27.3 h |
| coder7b-t | Qwen2.5-Coder-7B-distilled-gptoss120B-T | no such mode | 500 | 0.2% | 0.0% | 0.0% | 0.6% | 100.0% | 500 | 1 | 287,161 | 1.8 h |
| coder7b-baseline | Qwen2.5-Coder-7B-baseline | no such mode | 500 | 14.2% | 9.6% | 2.4% | 30.5% | 100.0% | 500 | 0 | 180,856 | 1.3 h |

## Paired comparisons (same problems)

| A | B | Both | Only A | Only B | Neither | A - B | McNemar p |
|---|---|---|---|---|---|---|---|
| qa | baseline | 13 | 23 | 8 | 456 | +3.0 pts | 0.011 |
| r | baseline | 16 | 46 | 5 | 433 | +8.2 pts | 2.3e-09 |
| t | baseline | 15 | 22 | 6 | 457 | +3.2 pts | 0.0037 |
| coder1.5b-qa | coder1.5b-baseline | 6 | 9 | 10 | 475 | -0.2 pts | 1 |
| coder1.5b-r | coder1.5b-baseline | 4 | 5 | 12 | 479 | -1.4 pts | 0.14 |
| coder1.5b-t | coder1.5b-baseline | 0 | 0 | 16 | 484 | -3.2 pts | 3.1e-05 |
| coder3b-qa | coder3b-baseline | 20 | 20 | 21 | 439 | -0.2 pts | 1 |
| coder3b-r | coder3b-baseline | 16 | 20 | 25 | 439 | -1.0 pts | 0.55 |
| coder3b-t | coder3b-baseline | 3 | 1 | 38 | 458 | -7.4 pts | 1.5e-10 |
| coder7b-qa | coder7b-baseline | 39 | 15 | 32 | 414 | -3.4 pts | 0.019 |
| coder7b-r | coder7b-baseline | 42 | 18 | 29 | 411 | -2.2 pts | 0.14 |
| coder7b-t | coder7b-baseline | 1 | 0 | 70 | 429 | -14.0 pts | 1.7e-21 |
| qa | teacher | 36 | 0 | 386 | 78 | -77.2 pts | 1.3e-116 |
| r | teacher | 62 | 0 | 360 | 78 | -72.0 pts | 8.5e-109 |
| t | teacher | 37 | 0 | 385 | 78 | -77.0 pts | 2.5e-116 |
| coder1.5b-qa | teacher | 15 | 0 | 407 | 78 | -81.4 pts | 6.1e-123 |
| coder1.5b-r | teacher | 9 | 0 | 413 | 78 | -82.6 pts | 9.5e-125 |
| coder1.5b-t | teacher | 0 | 0 | 422 | 78 | -84.4 pts | 1.8e-127 |
| coder3b-qa | teacher | 40 | 0 | 382 | 78 | -76.4 pts | 2e-115 |
| coder3b-r | teacher | 36 | 0 | 386 | 78 | -77.2 pts | 1.3e-116 |
| coder3b-t | teacher | 4 | 0 | 418 | 78 | -83.6 pts | 3e-126 |
| coder7b-qa | teacher | 54 | 0 | 368 | 78 | -73.6 pts | 3.3e-111 |
| coder7b-r | teacher | 60 | 0 | 362 | 78 | -72.4 pts | 2.1e-109 |
| coder7b-t | teacher | 1 | 0 | 421 | 78 | -84.2 pts | 3.7e-127 |
| baseline | teacher | 21 | 0 | 401 | 78 | -80.2 pts | 3.9e-121 |
| coder1.5b-baseline | teacher | 16 | 0 | 406 | 78 | -81.2 pts | 1.2e-122 |
| coder3b-baseline | teacher | 41 | 0 | 381 | 78 | -76.2 pts | 4.1e-115 |
| coder7b-baseline | teacher | 71 | 0 | 351 | 78 | -70.2 pts | 4.4e-106 |
