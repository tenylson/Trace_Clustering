import pm4py
import pandas as pd
from collections import Counter
from sklearn.cluster import KMeans

from pm4py.objects.log.importer.xes import importer as xes_importer
from pm4py.objects.log.exporter.xes import exporter as xes_exporter
from pm4py.algo.discovery.inductive import algorithm as inductive_miner
from pm4py.objects.conversion.process_tree import converter as pt_converter
from pm4py.visualization.petri_net import visualizer as pn_visualizer


log = xes_importer.apply("Road_Traffic_Fine_Management_Process.xes")


activities = sorted({
    event["concept:name"]
    for trace in log
    for event in trace
})

print("Atividades:", activities)


data = []

for trace in log:
    counter = Counter(event["concept:name"] for event in trace)

    row = {
        act: 1 if counter.get(act, 0) > 0 else 0
        for act in activities
    }

    data.append(row)

df = pd.DataFrame(data)


df.to_csv("activity_profiles_binary.csv", index=False)


k = 3
kmeans = KMeans(n_clusters=k, random_state=42, n_init=10)
labels = kmeans.fit_predict(df)

df_clustered = df.copy()
df_clustered["cluster"] = labels

df_clustered.to_csv("activity_profiles_binary_clustered.csv", index=False)



clusters = {i: [] for i in range(k)}

for trace, label in zip(log, labels):
    clusters[label].append(trace)


for i, traces in clusters.items():

    print(f"\nCluster {i}: {len(traces)} traces")

    if len(traces) == 0:
        print("Cluster vazio, pulando...")
        continue

    cluster_log = pm4py.objects.log.obj.EventLog(traces)


    xes_exporter.apply(cluster_log, f"cluster_{i}.xes")


    tree = inductive_miner.apply(cluster_log)
    net, im, fm = pt_converter.apply(tree)


    gviz = pn_visualizer.apply(net, im, fm)
    pn_visualizer.save(gviz, f"petri_cluster_{i}.png")

    print(f"Cluster {i} processado!")