import json, sys
a, b = int(sys.argv[1]), int(sys.argv[2])
for x in json.load(open("data/reworded/passages.json", encoding="utf-8"))[a:b]:
    print(f"#{x['pid']} {' '.join(x['context'].split())}")
