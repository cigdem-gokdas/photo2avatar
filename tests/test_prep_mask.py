import numpy as np

from photo2avatar.prep.mask import isolate_person


def scene():
    """A 'person' (head + body) and a 'cup' the matte also picked up, separate and touching the body."""
    H, W = 200, 200
    alpha = np.zeros((H, W), np.float32)
    labels = np.zeros((H, W), np.uint8)
    for (ys, xs), part in [((slice(20, 60), slice(80, 120)), 3),       # head
                           ((slice(60, 200), slice(50, 150)), 4)]:     # body
        alpha[ys, xs] = 1
        labels[ys, xs] = part
    alpha[150:190, 160:185] = 1                                  # cup, away from the body
    alpha[120:140, 150:158] = 1                                  # phone held against the body, "accessory"
    labels[120:140, 150:158] = 5
    alpha[30:40, 70:80] = 1                                      # earring, also "accessory"
    labels[30:40, 70:80] = 5
    alpha[170:200, 150:165] = 1                                  # table edge touching the body
    return alpha, labels


def test_objects_removed_person_kept():
    alpha, labels = scene()
    r = isolate_person(alpha, labels, (80, 20, 120, 60), margin_px=3)
    assert r.person_found
    assert r.alpha[40, 100] == 1 and r.alpha[100, 100] == 1      # head, body
    assert r.alpha[170, 172] == 0                                 # cup
    assert r.alpha[185, 160] == 0                                 # table beyond the margin
    assert r.alpha[130, 156] == 0                                 # phone
    assert r.alpha[35, 75] == 1                                   # earring
    assert 0.05 < r.removed_fraction < 0.2


def test_no_person_keeps_matte():
    alpha, _ = scene()
    r = isolate_person(alpha, np.zeros_like(alpha, np.uint8), (80, 20, 120, 60), margin_px=3)
    assert not r.person_found and np.array_equal(r.alpha, alpha)


def test_relabel_hair_takes_a_lit_fringe_but_not_a_hat_or_a_mug():
    from photo2avatar.prep.mask import relabel_hair

    lab = np.zeros((60, 60), np.uint8)
    rgb = np.zeros((60, 60, 3))
    lab[10:30, 5:15], rgb[10:30, 5:15] = 1, (0.40, 0.39, 0.38)            # hair in shade
    lab[10:20, 15:30], rgb[10:20, 15:30] = 5, (0.78, 0.77, 0.76)          # its lit fringe, called accessory
    lab[2:10, 5:15], rgb[2:10, 5:15] = 5, (0.70, 0.15, 0.15)              # a red hat touching the hair
    lab[50:58, 5:15], rgb[50:58, 5:15] = 5, (0.60, 0.59, 0.58)            # a grey mug below the chin
    out = relabel_hair(lab, rgb, chin_y=40)
    assert (out[10:20, 15:30] == 1).all()
    assert (out[2:10, 5:15] == 5).all() and (out[50:58, 5:15] == 5).all()


def test_forehead_labelled_hair_goes_back_to_the_face():
    from photo2avatar.prep.mask import settle_hairline

    rgb = np.zeros((200, 200, 3), np.uint8)
    labels = np.zeros((200, 200), np.uint8)
    rgb[20:60, 60:140], labels[20:75, 60:140] = [60, 45, 35], 1
    rgb[60:160, 60:140], labels[75:160, 60:140] = [205, 165, 140], 3
    out = settle_hairline(rgb, labels, 120)
    assert (out[62:75, 65:135] == 3).all() and (out[20:58, 60:140] == 1).all()
    rgb[20:60, 60:140] = [215, 190, 165]                          # blond hair close to the skin's colour: no guess
    assert (settle_hairline(rgb, labels, 120) == labels).all()


def standing():
    labels = np.zeros((600, 200), np.uint8)
    labels[20:60, 80:120] = 3
    labels[60:540, 70:130] = 4
    labels[540:570, 70:130] = 5                 # pale shoes, labelled as accessories
    labels[300:360, 131:170] = 5                # a bag at the hip
    labels[540:570, 170:195] = 5                # and one on the floor beside
    return (labels > 0).astype(np.float32), labels


def test_shoes_stay_and_bags_go():
    alpha, labels = standing()
    r = isolate_person(alpha, labels, (80, 20, 120, 60), margin_px=3)
    assert r.alpha[565, 100] == 1
    assert r.alpha[330, 160] == 0 and r.alpha[555, 185] == 0


def test_a_cup_below_a_bust_is_no_shoe():
    alpha, labels = standing()
    r = isolate_person(alpha[450:], np.where(labels == 4, 4, labels)[450:], (80, 0, 120, 60), margin_px=3)
    assert r.alpha[-32, 100] == 0


def test_a_wide_brim_stays_whole():
    labels = np.zeros((300, 400), np.uint8)
    labels[80:160, 170:230] = 3
    labels[160:300, 120:280] = 4
    labels[30:90, 40:360] = 5                    # a hat much wider than the face
    labels[200:240, 285:330] = 5                 # something held beside the body
    r = isolate_person((labels > 0).astype(np.float32), labels, (170, 70, 230, 160), margin_px=3)
    assert r.alpha[60, 45] == 1 and r.alpha[60, 355] == 1
    assert r.alpha[220, 320] == 0
