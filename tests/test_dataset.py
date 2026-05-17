from src.dataset import DateConditionDataset


def test_dataset_loads_full_date_file():
    dataset = DateConditionDataset("data.txt")

    assert len(dataset) == 146462
    first = dataset[0]
    assert first["conditions"].shape[0] == 62
    assert first["dates"].tolist() == [0, 0, 0]

