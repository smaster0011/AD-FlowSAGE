import pandas as pd
from adflowsage.network_assembly import assign_reliability
def test_reliability_and_core():
    frame=pd.DataFrame({"FULL_class_A_core37":[1,0,0],"FULL_matched_recurrence_min_K15000":[5,3,1]}); result=assign_reliability(frame); assert result.reliability_class.tolist()==["A_core37","B_recurrent_stable","C_network_expansion"]
