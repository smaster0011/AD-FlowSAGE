import pytest
from adflowsage.analysis import assert_grouped_split
def test_reverse_pair_leakage_rejected():
    with pytest.raises(ValueError): assert_grouped_split([{"source":"a","target":"b"}],[{"source":"b","target":"a"}],"SOURCE")
