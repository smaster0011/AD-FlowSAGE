from adflowsage.analysis import choose_f1_threshold
def test_f1_threshold():
    threshold,f1=choose_f1_threshold([1,1,0,0],[.9,.8,.4,.1]); assert f1==1 and .4<threshold<=.8
