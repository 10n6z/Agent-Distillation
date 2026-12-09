# APPS test evaluation (500 problems, every model in opencode)

| Run | Model | Thinking | Finished | Resolved | interview | competition | introductory | Has solution | of which from chat | Cut at output limit | Output tokens | Session time |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| qa | Qwen3-1.7B-distilled-gptoss120B-QA | False | 500 | 7.2% | 3.6% | 0.0% | 18.0% | 100.0% | 500 | 0 | 166,062 | 0.6 h |
| r | Qwen3-1.7B-distilled-gptoss120B-R | True | 500 | 10.6% | 6.6% | 0.6% | 24.6% | 89.0% | 445 | 255 | 2,257,680 | 4.2 h |
| t | Qwen3-1.7B-distilled-gptoss120B-T | False | 500 | 7.4% | 4.2% | 0.0% | 18.0% | 100.0% | 0 | 7 | 1,167,693 | 2.3 h |
| teacher | gpt-oss-120b-apps | medium | 500 | 84.4% | 85.6% | 74.7% | 92.8% | 100.0% | 78 | 0 | 2,073,267 | 5.5 h |
| baseline | Qwen3-1.7B-baseline | False | 500 | 4.2% | 0.6% | 0.0% | 12.0% | 97.8% | 300 | 0 | 1,050,513 | 4.3 h |

## Paired comparisons (same problems)

| A | B | Both | Only A | Only B | Neither | A - B | McNemar p |
|---|---|---|---|---|---|---|---|
| qa | baseline | 13 | 23 | 8 | 456 | +3.0 pts | 0.011 |
| r | baseline | 11 | 42 | 10 | 437 | +6.4 pts | 9.1e-06 |
| t | baseline | 15 | 22 | 6 | 457 | +3.2 pts | 0.0037 |
| qa | teacher | 36 | 0 | 386 | 78 | -77.2 pts | 1.3e-116 |
| r | teacher | 53 | 0 | 369 | 78 | -73.8 pts | 1.7e-111 |
| t | teacher | 37 | 0 | 385 | 78 | -77.0 pts | 2.5e-116 |
| baseline | teacher | 21 | 0 | 401 | 78 | -80.2 pts | 3.9e-121 |
