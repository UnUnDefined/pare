"""Print per-call medians and relative performance from a raw sample file."""
import csv
import statistics as st
import sys
from collections import defaultdict

groups = defaultdict(lambda: defaultdict(list))
with open(sys.argv[1]) as samples:
    for row in csv.DictReader(samples):
        key = row['task'], row['case'], int(row['bytes'])
        groups[key][row['variant']].append(int(row['ns']) / int(row['calls']))
for key, rows in groups.items():
    names = ['rust', 'memchr3', 'pare4', 'pare3'] if key[0] == 'first' else ['rust', 'memchr2', 'pare32', 'pare_auto']
    med = [st.median(rows[name]) for name in names]
    print(f"{key[1]:12} {key[2]:9} bytes   ", '  '.join(f'{name}: {x:10.1f}' for name, x in zip(names, med)),
          f' ns    library/new {med[1]/med[3]:.3f}x  old/new {med[2]/med[3]:.3f}x')
