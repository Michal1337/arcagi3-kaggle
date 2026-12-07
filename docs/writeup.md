# 8th Public Place Solution Writeup

Thank you to the ARC Prize Foundation and Kaggle for organising the competition.

## 1. Solution Summary

The solution can be split into 3 main parts:

1. **Harness Engineering.** The model plays each game through tools: batches of actions with an exact report of what changed, a Python tool with every frame of the current level preloaded for exact analysis, and a persistent workspace with `notes.md`. Before every context compaction it rewrites its notes. 
2. **Scheduling.** The 110 games share 38 model sessions for 9 hours. A game gives up its session at each context compaction, and the free session goes to the game whose current level is worth the most, discounted by the tokens already spent on it. A level on which the model has generated 135k tokens without completing it **starts over** from a clean level-up state, with a list of what did not work.
3. **Serving.** Qwen3.8-Flash-Next (mixed NVFP4/FP8) runs on the single RTX PRO 6000, with 192 of 512 routed experts per layer pruned on average, an integer K5/V6 KV cache, MTP speculative decoding and prefix caching across turns. 38 sessions share 4.07M KV tokens at about 2,000 generated tokens per second.

![Graphical abstract](graphical_abstract.png)

## 2. Harness

Each game gets a persistent workspace with `notes.md` and the model's own Python files, which survive both level changes and context compactions. The system prompt's only task is "complete as many levels as you can", with no mention of action efficiency. The agent already used fewer actions than the human baseline (median 0.72x), and almost 90% of the lost points came from levels it never completed. 

### 2.1 Tools

Only `act` costs game actions; every other tool is free.

| Tool | What it does |
|---|---|
| `act` | Plays a batch of actions, e.g. `["ACTION1", "ACTION6 12 30"]`, and reports what each action changed. |
| `look` | Returns the exact colour values of a region of any frame of the current level. |
| `python` | Runs code in a fresh sandboxed process with the level's frames, actions and animations preloaded, plus helpers (`objects`, `changes`, `show`, `runs`, `timeline`, ...). It has a 30 s limit, and only the workspace is visible. |
| `read_file`, `write_file`, `edit_file` | Work on the workspace: the parsers and solvers the model reuses across levels. |
| `notes` | Appends an entry to `notes.md`, or rewrites the whole file. |

### 2.2 Action Report

For each action, `act` reports the exact cells that changed with their colours, a scroll of the whole view, or a board back to an earlier state, and an "objects:" line from a small game-agnostic tracker. The tracker names each object of the level with a letter that stays with it, and reports which objects moved, turned, changed, appeared or disappeared. At the end, the report lists the HUD bars with their cell counts, and the current frame comes as an image at 15 px per cell. The objects and HUD bars are detected automatically, so they can be wrong. A batch stops at a level-up, a game over, or the same action changing nothing twice in a row.

### 2.3 Context Compaction

The context is 110k tokens, plus up to 32k tokens for the model's next reply. When the context passes the budget, the harness compacts it in three steps:
1. It shows the model its current notes and asks for one rewrite of `notes.md`, in fixed sections: Actions, Objects & HUD, Rules (verified), Solved levels, This level (what was tested and what each test showed), Failed ideas and Files.
2. It keeps the newest whole turns, with their reasoning and the rewrite turn, up to 60% of the budget.
3. It appends a state message: the level, the number of actions so far, the current frame as an image, and the file list.

```
Before Compaction: [system prompt] [level start] [turn 1] ... [turn 30] [notes request] [notes turn]
After Compaction:  [system prompt] [one-line compaction note] [turn 21] ... [turn 30] [notes request] [notes turn] [state]
```

In my ARC-AGI-2 solution, I found this approach more token-efficient than the popular one of dropping the earliest turns up to a context fraction, and decided to use it here too. Keeping the reasoning of the notes turn was critical for this approach. Without the reasoning, the score dropped significantly.

### 2.4 How I improved the harness

Apart from the standard A/B testing by score and Claude analysing the traces for issues, I did one interesting thing I would like to share. After every local session, the harness asked the model the following questions:

> *... One last question, about the harness rather than the game ...*
> *1. What worked well – what helped you most, and how?*
> *2. What hindered you – what was missing, slow, confusing or misleading? Where did you lose the most actions or turns, and was the harness part of the reason?*
> *3. What would you change or add (tools, observations, instructions) to play better?*

While Qwen is a weaker model than Claude and doesn't see the bigger picture of the competition, it always gave me some hints on what to test next or whether my change was going in a good direction. Here are a few of its suggestions:

| Suggestion | Answers asking for it |
|---|---|
| A numeric HUD line per action (steps left, lives, cost per action) | ~115 of 150 |
| A structured summary of objects and state after each action | ~95 of 150 |
| A free probe, dry run or click-target preview | ~80 of 150 |
| A reason for every refused or empty action | ~75 of 150 |
| A goal or progress readout | ~55 of 150 |
| Undo or checkpoints | ~50 of 150 |
| Rulers every 4 cells, or zoom | ~27 of 150 |

Unfortunately, implementing its requests didn't always improve the score, often even decreasing it. But I have to admit that a few finer implementation details came from its suggestions.

## 3. Scheduling

With so many games, it was important to put the tokens towards levels that were progressing. The framework starts all 110 games at once. A gate in the harness lets at most 38 games call the model at a time:
- A game keeps its session until its next context compaction. Its prompt is recomputed there anyway, so handing the session over costs no KV cache or extra prefill.
- A free session goes first to a game that has not started yet, then to a game still on its first attempt at level 1, then to the waiting game with the highest value.
- A level's value is `w × 0.5^((t / 256k)²)`, where `w` is its weight in the score and `t` is the number of work tokens already spent on the level, restarts included.

### 3.1 Level Restarts

I tried many approaches to unstick levels, and the mechanism was the same on every stuck level: a wrong observation led the model to conclude that the goal was impossible, and it started inventing a new goal or ran in circles. In the end, I concluded that it is just an intelligence gap. Often the model makes correct observations and solves a level; sometimes it makes wrong ones and gets stuck. In the last days, I noticed that the tokens spent on a level were a relatively good indicator of a stuck level: about 97% of solved levels took under 135k tokens.

My final submission added level restarts; a level is restarted at most twice. Once the model has generated 135k tokens on a level without completing it, the next compaction is replaced by a restart:
1. The attempt's last turn is a plain-text answer to:

   > *"In a few short bullet points: what did not work in this attempt – beliefs about the game that turned out wrong, approaches and action sequences that led nowhere."*
2. The conversation, the notes, the workspace files and the trackers all go back to how they were when the level began, and the game plays a RESET of the level.
3. The new attempt reads every earlier attempt's answer right after the level start. These answers are presented as coming from earlier sessions of its own that are not part of this conversation.

The idea was that when a level gets stuck it's better to give the model a fresh start instead of hoping it gets unstuck on its own by burning a ton of tokens. In 5 local runs with restarts at 150k, 3 without the "what did not work" feedback and 2 with it:

| Attempt | Generated tokens per solved level |
|---|---|
| Past 150k, without restarts | 902k |
| After a restart, without feedback | 423k |
| After a restart, with feedback | 221k |

Although I managed only one submission with my full speed stack and one with the full speed stack + level restarts, my LB increased from 44 to 54.

## 4. Serving

The model is served with a patched vLLM on a single RTX PRO 6000, at about 2,000 generated tokens per second on average.

| Part | Configuration |
|---|---|
| Model | primitive-ai's mixed Qwen3.8-Flash-Next checkpoint: NVFP4 experts, FP8 projections. |
| Sampling | Temperature 0.6, top-p 0.95, top-k 20, thinking mode, up to 32k tokens per turn. |
| Drafter | MTP with 3 draft tokens, mean acceptance length 2.86. |
| Engine | lordhansolo's 2nd-place Milestone-2 vLLM runtime and my 36 patches. |
| Concurrency | 38 sessions sharing 4.07M KV tokens, about 107k each. |

I pruned the experts iteratively by router mass on recorded game traffic, in 3 steps of 3,072, with each layer's count chosen in blocks of 32: 96 to 288 of 512 per layer, 192 on average. The patches add a fused NVFP4 MoE kernel, the integer KV cache, expert pruning, smaller draft and LM-head vocabularies, and prefix caching across turns: about 96% of prompt tokens come from the cache. 
