# Cloudflare Workers AI for the Clef classifier: setup, free limit, tracing

The `clef` query classifier calls Cloudflare's **Clef** decision model on Workers AI once per question
(PLAN.md §14). This page covers the credentials, how the free allowance works, the stopper the app has
built in, the extra limits you can set on Cloudflare's side, and where to watch it all.

## 1. Credentials

1. **Account ID:** in the Cloudflare dashboard, open **AI → Workers AI**. The REST API panel shows the
   account ID. It is also in the dashboard URL (`dash.cloudflare.com/<account id>/...`).
2. **API token:** **My Profile → API Tokens → Create Token → Custom token**. Cloudflare's REST API guide
   asks for two account permissions: **Workers AI: Read** and **Workers AI: Edit**. Limit it to your
   account, and give it an expiry date if you like.
3. Put both in `.env` (never in `.env.example`, which git tracks):

   ```
   CLOUDFLARE_ACCOUNT_ID=...
   CLOUDFLARE_API_TOKEN=...
   ```

4. Check it with one question:

   ```bash
   uv run dnd intent classify "Can a Wizard cast Fireball?" -c clef
   ```

## 2. How the free allowance works

- Every Cloudflare account gets **10,000 neurons a day** of Workers AI for free, on the Free and the Paid
  Workers plans. The day resets at **00:00 UTC**.
- Clef bills input tokens only. A question here is about 740–780 tokens (the question, the hints from the
  title index and the 12 option descriptions):

  | `INTENT_CLEF_MODEL` | Neurons per 1M input tokens | Neurons per question | Questions per day, free | Accuracy on the eval set |
  |---|---|---|---|---|
  | `clef-2` (default) | 21,818 | ~16.5 | ~600 | 0.99 |
  | `clef-flash` | 3,455 | ~2.6 | ~3,900 | 0.95 |

- **Workers Free plan:** after 10,000 neurons Cloudflare refuses further calls until 00:00 UTC (HTTP 429,
  error code `3036`, "you have used up your daily free allocation"). You can never be charged: the plan is
  a hard cap by itself.
- **Workers Paid plan:** usage past 10,000 neurons is billed at $0.011 per 1,000 neurons, and Cloudflare
  has **no built-in hard cap** for Workers AI. With `clef-2` that is about $0.18 per 1,000 questions past
  the free ones.
- The 10,000 neurons are shared by everything on the account: other Workers AI models, other apps, and
  the eval script (`eval/run_intent_eval.py` uses ~2,400 neurons per run with `clef-2`).

Your plan is shown under **Workers & Pages** in the dashboard.

## 3. The stopper built into the app

The app counts its own usage and stops calling Clef before the free allowance is gone:

| Setting | Default | Effect |
|---|---|---|
| `INTENT_CLEF_DAILY_NEURONS` | `9000` | Clef calls stop for the rest of the UTC day once this many neurons are used. The 1,000 left is headroom for other usage and for estimates that are slightly off |
| `INTENT_CLEF_DAILY_NEURONS=0` | | Kill switch: Clef is never called |
| `INTENT_CLEF_MODEL=clef-flash` | | ~6× more questions per day for the same neurons, at 0.95 instead of 0.99 accuracy |

How it works (`src/dnd_search/intent/budget.py`):

- After each call, the input tokens and the estimated neurons are added to today's row in the
  `inference_usage` table. The count lives in Postgres, so every API process, the CLI and the eval share
  it, and it survives restarts.
- Before each call, if today's neurons have reached the budget, the call is skipped. The question is still
  answered normally; its classification is saved as `unknown` with a "skipped" note, and the trace shows a
  warning. The server log says so once a day.
- If Cloudflare itself answers with code `3036` (for example because something else on the account used
  the allowance), the app marks the day as used up and stops calling until 00:00 UTC.
- Calls that run at the same moment can overshoot the budget by a few questions; the headroom covers that.

See today's and recent usage:

```bash
uv run dnd intent usage            # last 7 UTC days: calls, tokens, neurons, % of budget, skipped calls
```

## 4. Limits you can add on Cloudflare's side

None of these is needed on the Workers Free plan, which already stops at 10,000 neurons.

- **Stay on Workers Free** if this account only runs this app. That is the only true hard cap.
- **Billing notification (Workers Paid):** **Notifications → Add → Usage Based Billing** sends an email
  when a product's usage passes a threshold you set. Cloudflare's docs show it for pay-as-you-go
  accounts; check that Workers AI is in the product list for your account.
- **AI Gateway spend limits:** AI Gateway (**AI → AI Gateway**) has rate limiting and spend-limit
  policies (a USD limit per hour, day, week or month; daily ones reset at 00:00 UTC; over the limit it
  returns 429). Cloudflare documents them for traffic sent through a gateway. It does not document routing
  the `/ai/run/@cf/cloudflare/clef-2` decision endpoint through a gateway, so the app does not use it.

## 5. Watching it

- **Langfuse:** each Clef call is a `clef-decision` generation under the question's `intent-clef` span.
  It shows:
  - the request: the question, the page names found in it, the instructions and the options;
  - every label's probability, most likely first;
  - input tokens, and the cost at list price (the real cost is $0 inside the free allowance);
  - metadata: `neurons` for the call, `neurons_today` and `daily_neuron_budget`.

  A skipped call has no generation; the `intent-clef` span carries a warning instead. In Langfuse,
  filter observations by name `clef-decision` to see latency, tokens and cost over time.
- **Cloudflare dashboard:** **AI → Workers AI** shows the account's neuron usage, the number to compare
  with `dnd intent usage` (which only counts this app).
