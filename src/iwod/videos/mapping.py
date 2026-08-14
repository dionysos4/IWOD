def _load_ids(ids_or_path):
    """
    Akzeptiert entweder:
    - eine Liste/ein Iterable von ints, z.B. [27, 28, 33]
    - einen Dateipfad (str) zu einer Datei mit einer ID pro Zeile,
      z.B. "000001\n000002\n000004\n..."
    """
    if isinstance(ids_or_path, str):
        with open(ids_or_path) as f:
            return [int(line.strip()) for line in f if line.strip()]
    return [int(x) for x in ids_or_path]


def group_ids_by_drive(train_ids, rand_path="train_rand.txt", mapping_path="train_mapping.txt"):
    """
    Nimmt entweder eine Liste von Trainingsbild-IDs (int, z.B. 27 fuer
    000027.png) ODER einen Dateipfad zu einer Datei mit einer ID pro Zeile,
    und gibt ein dict zurueck: {drive_name: [train_id, train_id, ...]}

    Die train_ids im Ergebnis sind genau die Nummern deiner .png-Dateien
    (z.B. 27 fuer 000027.png), sortiert innerhalb jeder Sequenz.
    """
    train_ids = _load_ids(train_ids)

    with open(rand_path) as f:
        rand_ids = [int(x) for x in f.read().strip().split(',')]

    mapping = []
    with open(mapping_path) as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            date, drive, frame = line.split(' ')
            mapping.append((date, drive, int(frame)))

    result = {}
    for tid in train_ids:
        r = rand_ids[tid]                 # 1-indexiert
        date, drive, frame = mapping[r - 1]
        tid_str = f"{tid:06d}"
        
        # Speichere die originale Frame-Nummer zusammen mit der Bild-ID
        result.setdefault(drive, []).append((int(frame), tid_str))

    for drive in result:
        # 1. Sortiere die Liste nach der originalen Frame-Nummer (chronologisch)
        result[drive].sort(key=lambda x: x[0])
        
        # 2. Wirf die Frame-Nummern weg und behalte nur die sortierten Bild-IDs
        result[drive] = [item[1] for item in result[drive]]

    return result   



if __name__ == "__main__":

    randn_file = "/home/dennis/git_repos/IWOD/kitti_tools/mapping/train_rand.txt"
    mapping_file = "/home/dennis/git_repos/IWOD/kitti_tools/mapping/train_mapping.txt"
    val_test_file = "/home/dennis/git_repos/IWOD/config/kitti_config/val_test.txt"

    grouped = group_ids_by_drive(val_test_file, rand_path=randn_file, mapping_path=mapping_file)

    # Beispiel 2: IDs aus einer Datei (eine ID pro Zeile, z.B. "000001", "000002", ...)
    # grouped = group_ids_by_drive("meine_ids.txt")

    for drive, frames in grouped.items():
        print(drive, frames)