"""Search and rescue (SAR) and inspection missions.

Design boundaries (deliberate):
  * Detections are anonymous ("a person", "a vehicle"). No appearance
    signatures, re-identification features or identity are stored or handed
    off; hand-off packages carry positions, uncertainties and search state.
  * The only "follow" mode is cooperative: the subject carries an opt-in
    beacon. If the beacon link drops, the drone holds and returns; it never
    searches for the subject.
"""
