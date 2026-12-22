import numpy as np

from guardrails.carmodel import CarLook, CarVote

CLASSES = ["?|?", "Hyundai|i10", "Hyundai|i20", "Hyundai|other", "Maruti Suzuki|Dzire", "Maruti Suzuki|Swift"]
CUTS = [(1.01, 1.01), (.85, .97), (.8, .8)]      # by width: under 80 px, under 150 px, wider; (brand, model)


def look(width=200, **p):
    """A view with these class probabilities (by position, c5=.9), the rest spread evenly."""
    q = np.zeros(len(CLASSES))
    for k, v in p.items(): q[int(k[1:])] = v
    q[q == 0] = (1 - q.sum()) / (q == 0).sum()
    return CarLook(q, width)


def vote(*looks):
    v = CarVote(CLASSES, CUTS)
    for k in looks: v.add(k)
    return v.result()


def test_names_a_sure_car():
    g = vote(look(c5=.95))
    assert (g.brand, g.model, g.views) == ("Maruti Suzuki", "Swift", 1)
    assert str(g) == "Maruti Suzuki Swift?"


def test_no_answer_over_a_guess():
    assert vote() is None and vote(None) is None
    assert vote(look(c5=.4, c1=.35)) is None


def test_brand_only_when_models_tie():
    g = vote(look(c4=.48, c5=.48))
    assert (g.brand, g.model) == ("Maruti Suzuki", None) and str(g) == "Maruti Suzuki?"


def test_never_says_unknown_or_other():
    assert vote(look(c0=.97)) is None
    g = vote(look(c3=.97))
    assert (g.brand, g.model) == ("Hyundai", None)


def test_small_or_broken_views_do_not_count():
    assert vote(look(79, c5=.99)) is None
    assert vote(look(200, c5=.95), *[look(70, c1=.99)] * 9).model == "Swift"
    assert vote(CarLook(np.full(len(CLASSES), np.nan), 200)) is None
    assert vote(look(200, c5=.97), look(80, c5=.6, c1=.3)).model == "Swift"      # the wide view outweighs the narrow one


def test_one_bad_view_does_not_flip_a_track():
    assert vote(*[look(c5=.95)] * 4, look(c1=.6, c5=.2)).model == "Swift"
    g = vote(*[look(c5=.9)] * 4, look(c1=.95))       # a sure contradiction may silence the track, not turn it
    assert g is None or g.brand == "Maruti Suzuki"


def test_disagreeing_views_give_no_answer():
    assert vote(look(c5=.9), look(c1=.9)) is None


def test_repeating_a_view_adds_no_certainty():
    """Views of one car repeat the same mistake. PlateVote's formula made tracks surer than they were right."""
    one, many = look(c5=.7, c4=.2), [look(c5=.7, c4=.2)] * 20
    assert vote(one).model is None and vote(*many).model is None
    assert abs(vote(one).conf - vote(*many).conf) < 1e-9


def test_small_views_need_more_certainty():
    """At one shared threshold, answers at 60 px were right far less often than at 200 px."""
    assert vote(look(200, c5=.95)).model == "Swift"
    g = vote(look(100, c5=.95))
    assert (g.brand, g.model) == ("Maruti Suzuki", None)


def test_long_tracks_keep_only_the_widest_views():
    v = CarVote(CLASSES, CUTS)
    for w in range(80, 260): v.add(look(w, c5=.9))
    assert len(v.looks) == 40 and min(k.width for k in v.looks) == 220


def test_refuses_to_run_without_a_gpu(monkeypatch):
    """torch crashed the whole process at random on the CPU, which a hint is not worth."""
    import pytest, torch
    from guardrails.carmodel import CarModel
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False); monkeypatch.setattr(torch.backends.mps, "is_available", lambda: False)
    with pytest.raises(RuntimeError, match="need a GPU"): CarModel()


def test_one_car_never_lands_on_both_sides_of_the_split():
    """FGVD holds some scenes twice under unrelated names, so grouping by name alone put test cars in training."""
    import importlib.util
    from pathlib import Path
    spec = importlib.util.spec_from_file_location("carmodel_eval", Path(__file__).parent.parent / "eval/carmodel_eval.py")
    ev = importlib.util.module_from_spec(spec); spec.loader.exec_module(ev)
    rng = np.random.default_rng(0); v = rng.normal(size=(400, 1536)).astype(np.float32); g = np.array([f"drive{i // 10}" for i in range(400)])
    v[200:210] = v[:10] + rng.normal(size=(10, 1536)) * .05                       # drive20 is drive0 under another name
    sd = ev.split(v, g)
    assert set(sd[200:210]) == set(sd[:10]) and len(set(sd[:10])) == 1
    s = ev.alike(v[sd == "test"], v[sd == "train"])
    assert s.max() < .93 and {"train", "val", "test"} <= set(sd)


def test_photo_download_starts_on_a_new_machine(monkeypatch, tmp_path):
    """It used to stop at once when its folder did not exist yet."""
    import importlib.util
    from pathlib import Path
    monkeypatch.setattr("sys.argv", ["get_commons_cars.py"])
    spec = importlib.util.spec_from_file_location("get_commons_cars", Path(__file__).parent.parent / "eval/get_commons_cars.py")
    module = importlib.util.module_from_spec(spec); spec.loader.exec_module(module)
    monkeypatch.setattr(module, "OUT", tmp_path / "carmodels/commons"); monkeypatch.setattr(module, "CARS", {})
    module.main()
    assert (tmp_path / "carmodels/commons/credits.jsonl").exists()
