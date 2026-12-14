"""Drive the bound tree's real issued reader through the prefetcher.

Imports only from the bound source copy. Each delivery is validated once more by
the consumer, as the grouped dispatcher does, then released. Writes per-batch
records (JSON) and the concatenated raw feature/label/weight bytes. Usage:
    python -B -P run_reader.py <config.json> <cases.json> <case-name> <out.json> <raw.bin>
"""

from contextlib import closing
import hashlib
import json
from pathlib import Path
import sys
from unittest.mock import patch


def sha(data):
    return hashlib.sha256(data).hexdigest()


def main():
    config_path, cases_path, name = Path(sys.argv[1]), Path(sys.argv[2]), sys.argv[3]
    out_path, raw_path = Path(sys.argv[4]), Path(sys.argv[5])
    cases = json.loads(cases_path.read_bytes())
    case = next(row for row in cases['cases'] if row['name'] == name)
    config = json.loads(config_path.read_bytes())
    sys.path.insert(0, config['source']['root'])
    from tool.personal_wake_word.training_config import load_start_plan
    from tool.personal_wake_word.training_data import PersonalTrainingSource
    from tool.personal_wake_word.training_prefetch import PrefetchedTrainingSource
    from tool.personal_wake_word import training_sample as sample
    from tool.personal_wake_word import issued_training as issued

    if case['mapping_cache'] is not None:
        # null: the reader's own production limits, whatever tree is bound
        issued.MAPPING_CACHE_LIMITS = case['mapping_cache']
    imported = issued.__file__
    holder = {}
    records = []
    # Linux custody (/proc boot_id, /sys/class/net) is unavailable on this host;
    # both trees receive the identical scripted observation.
    with patch.object(sample, 'observe_custody', return_value=config['transfer']['custody']):
        plan = load_start_plan(config_path)

        def factory():
            holder['source'] = PersonalTrainingSource(plan, config['runtime']['tensorflow_version'])
            return holder['source']

        with raw_path.open('xb') as raw:
            with PrefetchedTrainingSource(factory, policy=cases['prefetch_policy']) as prefetched:
                for epoch in case['epochs']:
                    with closing(prefetched.batches(epoch)) as batches:
                        for index, delivery in enumerate(batches):
                            for _ in range(cases['dispatcher_validations_per_delivery']):
                                prefetched.revalidate_delivery(delivery)
                            batch = delivery.batch
                            features = batch.features.tobytes()
                            raw.write(features)
                            raw.write(batch.labels.tobytes())
                            raw.write(batch.weights.tobytes())
                            records.append({
                                'epoch': epoch, 'index': index, 'size': len(delivery.draws),
                                'draws': [[draw.row_id, draw.position, draw.emitted_end, draw.label,
                                           draw.record_probability, draw.window_probability]
                                          for draw in delivery.draws],
                                'features_shape': list(batch.features.shape),
                                'features_dtype': str(batch.features.dtype),
                                'features_sha256': sha(features),
                                'labels_sha256': sha(batch.labels.tobytes()),
                                'weights_sha256': sha(batch.weights.tobytes()),
                                'groups_sha256': sha(json.dumps(list(batch.groups)).encode()),
                                'identity': batch.identity,
                                'delivery_feature_sha256': delivery.feature_sha256,
                                'delivery_receipt_sha256': delivery.receipt_sha256})
                            prefetched.release_delivery(delivery)
    io = holder['source'].io
    report = {'case': name, 'reader_module': imported, 'records': records,
              'distinct_records': len({draw[0] for row in records for draw in row['draws']}),
              'io': {key: value for key, value in io.items() if key != 'opened_pairs'},
              'raw_sha256': sha(raw_path.read_bytes()), 'raw_bytes': raw_path.stat().st_size}
    out_path.write_text(json.dumps(report, indent=1, sort_keys=True), encoding='utf-8')
    print(json.dumps({'batches': len(records), 'raw_sha256': report['raw_sha256'],
                      'distinct_records': report['distinct_records'], 'io': report['io']}))


if __name__ == '__main__':
    main()
