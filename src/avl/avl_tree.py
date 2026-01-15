"""AVL tree implementation."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Generic, Optional, TypeVar

K = TypeVar("K")
V = TypeVar("V")


@dataclass
class _Node(Generic[K, V]):
    """Internal node for the AVL tree."""

    key: K
    value: Optional[V]
    height: int = 1
    left: Optional[_Node[K, V]] = None
    right: Optional[_Node[K, V]] = None


class AVLTree(Generic[K, V]):
    """AVL tree with insert, delete, and search operations."""

    def __init__(self) -> None:
        self._root: Optional[_Node[K, V]] = None
        self._size: int = 0

    def insert(self, key: K, value: Optional[V] = None) -> None:
        """Insert a key/value pair into the tree."""
        self._root, inserted = self._insert(self._root, key, value)
        if inserted:
            self._size += 1

    def delete(self, key: K) -> bool:
        """Delete a key from the tree.

        Returns True if the key was present and deleted.
        """
        self._root, deleted = self._delete(self._root, key)
        if deleted:
            self._size -= 1
        return deleted

    def find(self, key: K) -> Optional[V]:
        """Return the value for a key, or None if not found."""
        node = self._root
        while node is not None:
            if key == node.key:
                return node.value
            if key < node.key:
                node = node.left
            else:
                node = node.right
        return None

    def contains(self, key: K) -> bool:
        """Return True if the key exists in the tree."""
        return self.find(key) is not None

    def size(self) -> int:
        """Return the number of nodes in the tree."""
        return self._size

    def inorder_keys(self) -> list[K]:
        """Return the keys in sorted order."""
        keys: list[K] = []

        def _traverse(node: Optional[_Node[K, V]]) -> None:
            if node is None:
                return
            _traverse(node.left)
            keys.append(node.key)
            _traverse(node.right)

        _traverse(self._root)
        return keys

    def _debug_validate(self) -> dict[str, int | bool]:
        """Return validation details for debugging or tests."""
        is_bst = self._is_bst(self._root, None, None)
        size, height, is_balanced = self._validate_balance(self._root)
        return {
            "is_bst": is_bst,
            "is_balanced": is_balanced,
            "size": size,
            "height": height,
        }

    def _insert(
        self, node: Optional[_Node[K, V]], key: K, value: Optional[V]
    ) -> tuple[Optional[_Node[K, V]], bool]:
        if node is None:
            return _Node(key=key, value=value), True
        if key == node.key:
            node.value = value
            return node, False
        if key < node.key:
            node.left, inserted = self._insert(node.left, key, value)
        else:
            node.right, inserted = self._insert(node.right, key, value)
        return self._rebalance(node), inserted

    def _delete(
        self, node: Optional[_Node[K, V]], key: K
    ) -> tuple[Optional[_Node[K, V]], bool]:
        if node is None:
            return None, False
        deleted = False
        if key < node.key:
            node.left, deleted = self._delete(node.left, key)
        elif key > node.key:
            node.right, deleted = self._delete(node.right, key)
        else:
            deleted = True
            if node.left is None:
                return node.right, True
            if node.right is None:
                return node.left, True
            successor = self._min_node(node.right)
            node.key = successor.key
            node.value = successor.value
            node.right, _ = self._delete(node.right, successor.key)
        return self._rebalance(node), deleted

    def _rebalance(self, node: _Node[K, V]) -> _Node[K, V]:
        self._update_height(node)
        balance = self._balance_factor(node)
        if balance > 1:
            if self._balance_factor(node.left) < 0:
                node.left = self._rotate_left(node.left)
            return self._rotate_right(node)
        if balance < -1:
            if self._balance_factor(node.right) > 0:
                node.right = self._rotate_right(node.right)
            return self._rotate_left(node)
        return node

    def _rotate_left(self, node: _Node[K, V]) -> _Node[K, V]:
        right = node.right
        if right is None:
            return node
        node.right = right.left
        right.left = node
        self._update_height(node)
        self._update_height(right)
        return right

    def _rotate_right(self, node: _Node[K, V]) -> _Node[K, V]:
        left = node.left
        if left is None:
            return node
        node.left = left.right
        left.right = node
        self._update_height(node)
        self._update_height(left)
        return left

    def _min_node(self, node: _Node[K, V]) -> _Node[K, V]:
        current = node
        while current.left is not None:
            current = current.left
        return current

    def _height(self, node: Optional[_Node[K, V]]) -> int:
        return node.height if node is not None else 0

    def _update_height(self, node: _Node[K, V]) -> None:
        node.height = 1 + max(self._height(node.left), self._height(node.right))

    def _balance_factor(self, node: Optional[_Node[K, V]]) -> int:
        if node is None:
            return 0
        return self._height(node.left) - self._height(node.right)

    def _is_bst(
        self, node: Optional[_Node[K, V]], min_key: Optional[K], max_key: Optional[K]
    ) -> bool:
        if node is None:
            return True
        if min_key is not None and node.key <= min_key:
            return False
        if max_key is not None and node.key >= max_key:
            return False
        return self._is_bst(node.left, min_key, node.key) and self._is_bst(
            node.right, node.key, max_key
        )

    def _validate_balance(
        self, node: Optional[_Node[K, V]]
    ) -> tuple[int, int, bool]:
        if node is None:
            return 0, 0, True
        left_size, left_height, left_ok = self._validate_balance(node.left)
        right_size, right_height, right_ok = self._validate_balance(node.right)
        height = 1 + max(left_height, right_height)
        balanced = abs(left_height - right_height) <= 1
        return (
            1 + left_size + right_size,
            height,
            left_ok and right_ok and balanced,
        )

    def __len__(self) -> int:
        """Return the number of nodes in the tree."""
        return self._size

    def __contains__(self, key: K) -> bool:
        """Return True if the key exists in the tree."""
        return self.contains(key)
