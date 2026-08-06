from adflowsage.analysis import choose_checkpoint
def test_near_best_aupr_then_direction(): assert choose_checkpoint([{"epoch":1,"validation_aupr":.8,"direction_balanced_accuracy":.5},{"epoch":2,"validation_aupr":.797,"direction_balanced_accuracy":.8}])["epoch"]==2
