from search import sample, load_model, encode_images, build_index, evaluate, report
import csv
photos, labels, names = sample()
model, processor = load_model()
index = build_index(encode_images(model,processor,photos))
rows = evaluate(model,processor,index,labels)
report(rows)
with open('results.csv','w',newline='') as f:
    writer = csv.DictWriter(f,fieldnames=list(rows[0]))
    writer.writeheader()
    writer.writerows(rows)
