# Block 4 predictions (write BEFORE the run)

Fill in the lines after each arrow. Edit this file in VS Code and save. When you are done, tell Claude "run".
Do not look at the inspector's answers for these 100 alerts first. The route split is already known:
**58 alerts go the vote route, 42 go to the LLM** (both models get the same split). The 58 are mostly Cosmetics and
e-cigarettes (Chemical), so the three systems can only differ on the 42.

Scored on 100 random LIBRARY alerts, one guess = first listed risk type. "Hit" = the first guess is a true risk type.

## Hit rate (first guess), 0 to 1
- Vote: 
- qwen2.5:7b: 
- qwen3:8b: 

## Risk-type macro-F1 (one guess)
- Vote: 
- qwen2.5:7b: 
- qwen3:8b: 

## Does a model beat the vote on macro-F1 with the margin of error fully above 0? (yes / no, which one)
- Answer: 

## Failed forms (after the one retry), out of 42 LLM-route alerts
- qwen2.5:7b: 
- qwen3:8b: 

## Fire recall (one guess): how many of the true Fire alerts get Fire as first guess?
- Vote: 
- qwen2.5:7b: 
- qwen3:8b: 

## Seconds per LLM-route alert (mean)
- qwen2.5:7b: 
- qwen3:8b: 

## Which model do you trust more for the dev run, and why (one line)?
- Answer: 

## Your confidence: low / medium / high
- Answer: 
