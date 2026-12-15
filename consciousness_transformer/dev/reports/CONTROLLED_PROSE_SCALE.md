# Controlled prose scaling gate

The frozen local checkpoint was evaluated on 40 cases covering eight vocabulary groups. Each group includes a complete containment path, the same path with a distractor, a missing link, a wrong relation, and conflicting evidence. The suite compares hand-specified semantic inputs, prose facts with a supplied semantic query, and the live pipeline. These are development diagnostics within containment.

The unfamiliar statement form produced 40/40 with hand-specified inputs, 21/40 live, and 23/88 exactly extracted fact occurrences. All 40 queries matched. Both supported conditions scored 0/8 live. The next training priority is fact extraction across vocabulary, argument roles, and sentence forms. Preserve independent vocabulary and wording splits and score supported answers separately from abstentions.

After the facts transfer, broaden the task beyond containment with ownership, transfers, and scoped negation. Keep oracle-input and live scores paired to localize errors. Use Colab for larger training after the local setup shows transferable fact extraction and supported-answer accuracy on a fresh panel.

Run from the repository root:

```powershell
.venv/Scripts/python.exe consciousness_transformer/scripts/eval_controlled_prose.py --goal-dir consciousness_transformer/runs/thought_loop/semantic_goal_shared --scale-panel
```

Add `--familiar-statement` to hold vocabulary and graph fixed while switching to a training sentence form. Raw summaries and per-case predictions are in CONTROLLED_PROSE_SCALE.json and CONTROLLED_PROSE_SCALE_FAMILIAR.json.

| Statement wording | Exact facts | Live answers and abstentions | Supported cases |
|---|---:|---:|---:|
| Familiar | 45/88 | 26/40 | 6/16 |
| Unfamiliar | 23/88 | 21/40 | 0/16 |

Both arms scored 40/40 with gold inputs and 40/40 exact queries. Familiar wording helps, but the vocabulary shift still causes substantial loss. Eight familiar-arm fact occurrences were seen in training because the distractor is reused. The unfamiliar arm had zero exact fact-sentence overlap. Both arms retained 5/5 lifecycle checks.

## Expanded reader experiment

We trained a separate prose bridge on 962 examples for 1,200 updates with seed 61. The original bridge used 174 examples and 2,226 updates. Both evaluations used the same frozen semantic_goal_shared checkpoint. The new curriculum added 18 nouns and two containment constructions. The eight main triples in each evaluation panel use nouns outside both curricula. Each panel repeats its eight triples across five scenarios, so the 40 cases are correlated.

| Panel | Supported answers, original to expanded | Correct abstentions | Exact fact occurrences |
|---|---:|---:|---:|
| Original scale panel, unfamiliar inversion | 0 to 12 / 16 | 21 to 19 / 24 | 23 to 50 / 88 |
| Same triples, familiar wording | 6 to 8 / 16 | 20 to 20 / 24 | 45 to 46 / 88 |
| Fresh confirmation panel, “The target holds the source” | 2 to 4 / 16 | 22 to 15 / 24 | 32 to 33 / 88 |

On the original inversion, both bridges identified every source, target and relation correctly. Source-kind accuracy rose from 27 to 71 of 88. On the fresh wording, source pointers fell from 88 to 67 and target pointers from 88 to 53. Both checkpoints solved all 40 cases on each scale panel with gold inputs. The expanded bridge retained all 27 original fixture answers and all five explicit memory lifecycle checks.

Keep the expanded checkpoint experimental. Before a larger run, cross noun groups with the same set of surface forms, train with the same update budget across curriculum sizes, and track pointer errors, supported answers and false answers on abstention cases separately. The fresh panel changes both nouns and wording, so it cannot isolate the cause of the regression.

Reproduce from consciousness_transformer with the project Python environment:

```powershell
python scripts/train_prose_bridge.py --expanded --updates 1200
python scripts/eval_controlled_prose.py --goal-dir runs/thought_loop/semantic_goal_shared --bridge-dir runs/thought_loop/prose_bridge_expanded --scale-panel --output runs/thought_loop/prose_bridge_expanded/scale.json
```

For the fresh comparison, add `--panel-file data/thought_loop/prose_confirmation_panel.json` and choose a separate output filename. Each row contains the annotated and predicted fields for every fact.
