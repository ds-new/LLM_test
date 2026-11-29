"""Builds a tiny fake Spider tree (real Spider is not available in the cloud)."""
import json
import os
import sqlite3


def make_db(path, ddl_and_rows):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    c = sqlite3.connect(path)
    for ddl, table, rows in ddl_and_rows:
        c.execute(ddl)
        if rows:
            c.executemany(f"INSERT INTO {table} VALUES ({','.join('?' * len(rows[0]))})", rows)
    c.commit()
    c.close()


def build_fake_spider(root, with_test=False):
    """10 train_spider DBs (db0..db9), 1 train_others DB (legacy), 2 dev DBs."""
    db_dir = os.path.join(root, "spider", "database")
    tables, train, others, dev = [], [], [], []
    for i in range(10):
        db = f"db{i}"
        make_db(os.path.join(db_dir, db, db + ".sqlite"), [
            ("CREATE TABLE singer (id INTEGER PRIMARY KEY, name TEXT, age INTEGER, score REAL)", "singer",
             [(k, f"s{k}", 20 + k, k / 3) for k in range(1, 6 + i)]),
            ("CREATE TABLE empty_t (x INTEGER)", "empty_t", []),
        ])
        tables.append({"db_id": db})
        # i+1 questions per db so the stratification has different sizes
        for q in range(i + 1):
            train.append({"db_id": db, "question": f"How many singers older than {20 + q}?",
                          "query": f"SELECT count(*) FROM singer WHERE age > {20 + q}"})
    # special cases on db0
    train += [
        {"db_id": "db0", "question": "How many singers older than 20?",           # duplicate, same SQL
         "query": "SELECT count(*)  FROM singer WHERE age > 20"},
        {"db_id": "db0", "question": "how many singers older than   20 ?".replace(" ?", "?"),  # dup, conflicting
         "query": "SELECT count(id) FROM singer WHERE age > 20"},
        {"db_id": "db0", "question": "Broken query", "query": "SELECT nope FROM singer"},
        {"db_id": "db0", "question": "Slow query",
         "query": "WITH RECURSIVE c(x) AS (SELECT 1 UNION ALL SELECT x+1 FROM c) SELECT count(*) FROM c"},
        {"db_id": "db0", "question": "Huge result",
         "query": "SELECT a.id, b.id, c.id FROM singer a, singer b, singer c"},
        {"db_id": "db0", "question": "Empty result", "query": "SELECT x FROM empty_t"},
        {"db_id": "db0", "question": "Names by age", "query": "SELECT name FROM singer ORDER BY age DESC"},
        {"db_id": "db_missing", "question": "Missing db", "query": "SELECT 1"},
    ]
    make_db(os.path.join(db_dir, "legacy", "legacy.sqlite"),
            [("CREATE TABLE paper (pid INTEGER, title TEXT)", "paper", [])])
    tables.append({"db_id": "legacy"})
    others.append({"db_id": "legacy", "question": "List paper titles", "query": "SELECT title FROM paper"})
    for j in range(2):
        db = f"dev{j}"
        make_db(os.path.join(db_dir, db, db + ".sqlite"), [
            ("CREATE TABLE t (a INTEGER, b TEXT)", "t", [(1, "x"), (2, "y")])])
        tables.append({"db_id": db})
        dev.append({"db_id": db, "question": "all a", "query": "SELECT a FROM t"})
        dev.append({"db_id": db, "question": "bad", "query": "SELECT zzz FROM t"})
    base = os.path.join(root, "spider")
    files = [("tables.json", tables), ("train_spider.json", train),
             ("train_others.json", others), ("dev.json", dev)]
    if with_test:
        # test_database/: its own copies; "dev0" re-uses a db_id of database/ with DIFFERENT content
        # (checks that test records point into test_database/, never database/)
        tdir = os.path.join(base, "test_database")
        make_db(os.path.join(tdir, "dev0", "dev0.sqlite"), [
            ("CREATE TABLE t (a INTEGER, b TEXT)", "t", [(7, "z")])])
        make_db(os.path.join(tdir, "testdb", "testdb.sqlite"), [
            ("CREATE TABLE u (x INTEGER)", "u", [(1,), (2,), (3,)])])
        test = [{"db_id": "dev0", "question": "all a", "query": "SELECT a FROM t"},
                {"db_id": "testdb", "question": "count u", "query": "SELECT count(*) FROM u"},
                {"db_id": "testdb", "question": "bad", "query": "SELECT nope FROM u"},
                {"db_id": "testdb", "question": "empty", "query": "SELECT x FROM u WHERE x > 9"},
                {"db_id": "testdb", "question": "count u", "query": "SELECT count(*) FROM u"},  # dup kept
                {"db_id": "missing_test_db", "question": "q", "query": "SELECT 1"}]
        files += [("test.json", test), ("test_tables.json", [{"db_id": "dev0"}, {"db_id": "testdb"}])]
    for name, obj in files:
        with open(os.path.join(base, name), "w") as f:
            json.dump(obj, f)
    return base
