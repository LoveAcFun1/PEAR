from transformers import PreTrainedModel, AutoTokenizer
import logging

from .abc import AbsRerankerModel

logger = logging.getLogger(__name__)


class CrossEncoderModel(AbsRerankerModel):
    """Model class for reranker.

    Args:
        base_model (PreTrainedModel): The underlying pre-trained model used for encoding and scoring input pairs.
        tokenizer (AutoTokenizer, optional): The tokenizer for encoding input text. Defaults to ``None``.
        train_batch_size (int, optional): The batch size to use. Defaults to ``4``.
    """
    def __init__(
        self,
        base_model: PreTrainedModel,
        tokenizer: AutoTokenizer = None,
        train_batch_size: int = 4,
    ):
        super().__init__(
            base_model,
            tokenizer=tokenizer,
            train_batch_size=train_batch_size,
        )

    def encode(self, features):
        """Encodes input features to logits.

        Args:
            features (dict): Dictionary with input features.

        Returns:
            torch.Tensor: The logits output from the model.
        """
        # 数据层应在模型位置编码上限内完成 query/document 的预算分配。
        # 这里不再静默裁剪，因为从尾部硬裁会优先删掉候选文档，导致训练仍能运行，
        # 但模型实际上看不到用于打分的完整候选证据。
        max_allowable_length = self.model.config.max_position_embeddings
        actual_length = features["input_ids"].shape[1]
        if actual_length > max_allowable_length:
            raise ValueError(
                f"输入长度 {actual_length} 超过模型位置编码上限 "
                f"{max_allowable_length}。请减小 query_max_len 或 passage_max_len。"
            )
        return self.model(**features, return_dict=True).logits
