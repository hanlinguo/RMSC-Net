"""Lossless variable-length batching for evaluation, without padding or subsampling."""


def collate_eval_samples(samples, collate):
    if not samples:
        raise ValueError("Cannot collate an empty evaluation batch")
    groups = {}
    for index, sample in enumerate(samples):
        count = sample["xs"].shape[1]
        if count < 1:
            raise ValueError("Evaluation samples must contain correspondences")
        indices, members = groups.setdefault(count, ([], []))
        indices.append(index)
        members.append(sample)

    if len(groups) == 1:
        return collate(samples)
    return {
        "_eval_batch_size": len(samples),
        "_eval_groups": [(indices, collate(members)) for indices, members in groups.values()],
    }


def iter_eval_samples(data_loader, model, to_device):
    """Run equal-length sub-batches and yield individual predictions in input order."""
    for packed in data_loader:
        if "_eval_groups" in packed:
            size = packed["_eval_batch_size"]
            groups = packed["_eval_groups"]
        else:
            size = packed["xs"].shape[0]
            groups = [(list(range(size)), packed)]

        predictions = [None] * size
        for indices, batch in groups:
            batch = to_device(batch)
            logits, matrices = model(batch)
            scores, matrix = logits[-1], matrices[-1]
            group_size = batch["xs"].shape[0]
            if len(indices) != group_size or scores.shape[0] != group_size or matrix.shape[0] != group_size:
                raise ValueError("Evaluation prediction batch size does not match its inputs")
            for local_index, original_index in enumerate(indices):
                if original_index < 0 or original_index >= size or predictions[original_index] is not None:
                    raise ValueError("Invalid or duplicate evaluation sample index")
                if group_size == 1:
                    predictions[original_index] = (batch, scores, matrix)
                else:
                    sample = {}
                    for key, value in batch.items():
                        if hasattr(value, "shape") and len(value.shape) > 0 and value.shape[0] == group_size:
                            sample[key] = value[local_index:local_index + 1]
                        else:
                            sample[key] = value
                    predictions[original_index] = (
                        sample, scores[local_index:local_index + 1], matrix[local_index:local_index + 1])
        for prediction in predictions:
            if prediction is None:
                raise ValueError("Missing evaluation prediction")
            yield prediction
