from src.experiments import bounded_path, bfs_path

def test_bounded_path_finds_reliable_route():
    adj={"a":{"b":(0.9,1),"c":(0.8,1)},
         "b":{"a":(0.9,1),"d":(0.9,1)},
         "c":{"a":(0.8,1),"d":(0.99,1)},
         "d":{"b":(0.9,1),"c":(0.99,1)}}
    path,_=bounded_path(adj,"a","d",max_hops=3,budget=100)
    assert path is not None
    assert len(path)==2

def test_bfs_shortest_hop():
    adj={"a":{"b":(.8,1),"c":(.8,1)},"b":{"a":(.8,1),"d":(.8,1)},
         "c":{"a":(.8,1),"d":(.8,1)},"d":{"b":(.8,1),"c":(.8,1)}}
    assert len(bfs_path(adj,"a","d"))==2
