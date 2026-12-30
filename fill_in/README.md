# Fill-in-the-blank version

Same 1,600 sentences and 32 versions as the A/B study; the in/for word is a blank and people type one word.
No A/B order and no entailment part, so 32 slots, 10 people per version = 320 people. 58 questions each
(50 sentences, 6 easy checks with answer in/for, 2 attention checks).

PCIbex: new project. Scripts: pcibex/main.js. Resources: pcibex/items.csv, pcibex/consent.html.
Rebuild the table:  python3 fill_in/build_fill.py
Results:            python3 fill_in/analyze_fill.py results.csv
Local test:         python3 fill_in/simulate_fill.py http://localhost:PORT/experiment.html 2
