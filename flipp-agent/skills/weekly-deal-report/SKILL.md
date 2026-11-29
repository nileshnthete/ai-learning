---
name: weekly-deal-report
description: Builds a weekly grocery deal report for a shopping list - searches Flipp for every item, compares price per unit across stores, and returns a fixed-format report with the best pick per item, a store plan and deal end dates. Use when the user gives several grocery items and asks for a weekly report, a shopping plan, or where to buy their list this week. Not for a quick price check on a single item, and not for non-grocery questions.
---

# Weekly deal report

## Steps

1. **Get the inputs.** The shopping list from the user's message. If no postal code is given,
   use the default and say so in the Notes.
2. **Search every item.** Call `search_flipp` once per item with `limit` 8, so there is
   enough choice per item. Do all items before writing anything.
3. **Work out price per unit.** For each listing that has one clear price and a size in its
   name, call `price_per_unit`. Do not call it for listings with:
   - a multi-buy price (e.g. "2/$7") or a bare number with no dollar context,
   - "see flyer" or no price,
   - no size anywhere in the name.
   Put those under "Couldn't compare" instead. Never guess a size or a price.
4. **Pick the best per item.** The lowest price per unit wins, comparing only results with
   the same unit (per L with per L, per kg with per kg). If no listing for an item could be
   compared, pick the lowest shelf price and write "shelf price, size unknown" in the
   Per unit column.
5. **Write the report** in exactly the format below. Nothing before the title.

## Report format

```
# Weekly deal report · <postal code>

| Item | Best pick | Store | Price | Per unit | Deal ends |
|---|---|---|---|---|---|
| <item> | <product name> | <store> | <price> | <e.g. $1.37/L> | <e.g. Nov 30> |

## Store plan
- **<store>:** <items to buy there>

## Couldn't compare
- <item>: <listing> - <reason: no size / multi-buy price / see flyer>
(Write "None" if every listing was comparable.)

## Notes
- At most 3 short lines: default postal code used, deals ending soonest, anything the user should check.
```

## Rules

- One table row per item on the list, in the order the user gave them.
- Every product, store, price and date must come from the tool results.
- Keep the report short: no introduction, no closing remarks.
