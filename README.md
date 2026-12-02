# pairwise-multiwindow-resize

## 领域

应用开发

## 主题

分屏多窗口尺寸变化

## 说明

布局按可用高度、键盘按可见区域避让、单例按窗口隔离。

## 目录

- `mobile/__init__.py`
- `mobile/multiwindow.py`：15 个待实现函数，当前全部抛出 `NotImplementedError`
- `tests/test_multiwindow.py`：15 个参数化用例
- `conftest.py`：把仓库根目录加入 `sys.path`

## 运行

```bash
python -m pytest -q
```

初始状态：15 个用例全部失败。
