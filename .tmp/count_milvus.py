from pymilvus import MilvusClient
c = MilvusClient("D:/milvus_lite/medical.db")
print("collections:", c.list_collections())
for name in c.list_collections():
    st = c.get_collection_stats(name)
    print(name, "rows:", st.get("row_count"))
    try:
        c.load_collection(name)
        q = c.query(name, filter="", output_fields=["doc_name"], limit=3)
        print("sample:", q)
    except Exception as e:
        print("query err", e)
