"""SMB 등 원격 스토리지 소스도 file_system 소스와 같은 결과로 추출한다 (SYN-8196).

원격 스토리지의 경로 객체(``SMBPath`` 등 UPath)는 ``os.PathLike`` 가 아니다.
fsspec memory 파일시스템의 UPath 가 같은 성질을 가져 원격 소스를 대신한다.
"""

from __future__ import annotations

import os
import shutil
from pathlib import Path

import cv2
import numpy as np
import pytest
from upath import UPath

from plugin.steps import ExtractVideoFramesStep


class Context:
    def __init__(self, organized_files: list[dict], pathlib_cwd) -> None:
        self.organized_files = organized_files
        self.pathlib_cwd = pathlib_cwd
        self.params: dict = {'extra_params': {'extracted_frame_per_second': 1, 'output_format': 'jpg'}}

    def log(self, event: str, data: dict, file: str | None = None) -> None:
        pass


@pytest.fixture(params=['file_system', 'remote'])
def source_root(request, tmp_path: Path):
    if request.param == 'file_system':
        return tmp_path / 'source'
    return UPath(f'memory:///syn-8196/{tmp_path.name}')


def _three_second_video(path: Path) -> None:
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*'mp4v'), 5, (32, 24))
    for i in range(15):
        writer.write(np.full((24, 32, 3), i * 15, dtype=np.uint8))
    writer.release()


def test_video_source_extracts_frames_locally(source_root, tmp_path: Path) -> None:
    sample = tmp_path / 'clip.mp4'
    _three_second_video(sample)
    source = source_root / 'image_1' / 'clip.mp4'
    source.parent.mkdir(parents=True, exist_ok=True)
    source.write_bytes(sample.read_bytes())
    context = Context([{'files': {'image_1': source}, 'meta': {}}], source_root)
    step = ExtractVideoFramesStep()

    assert not step.can_skip(context)
    result = step.execute(context)

    try:
        assert result.success, result.error
        frames = [entry['files']['image_1'] for entry in context.organized_files]
        assert [p.name for p in frames] == ['clip_000000.jpg', 'clip_000005.jpg', 'clip_000010.jpg']
        assert all(isinstance(p, Path) and p.stat().st_size > 0 for p in frames)
        assert {entry['meta']['origin_file_format'] for entry in context.organized_files} == {'mp4'}
        if not isinstance(source_root, os.PathLike):
            assert [p.name for p in source_root.rglob('*') if p.is_file()] == ['clip.mp4']
    finally:
        shutil.rmtree(context.params.get('temp_path', ''), ignore_errors=True)
