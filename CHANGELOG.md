# Changelog

이 플러그인의 주요 변경을 기록한다.
포맷은 [Keep a Changelog](https://keepachangelog.com/), 버전은 SemVer 를 따른다.

## [Unreleased]

## [2.2.0] - 2026-12-02

### Changed
- `synapse-sdk` 핀 `2026.2.10` → `2026.2.48` (SYN-8336). 플러그인 코드 변경은 없다.
  - SDK 2026.2.48(SYN-8336): 한 회차에 내용이 같은 파일이 둘 있으면 하나만 올리고 나머지는 건너뜀으로 보고한다(`LOCAL_DUPLICATES_SKIPPED`, `data_files` metric 의 `skipped`). backend 가 이 회차에서 앞서 만든 유닛에 합친 입력은 유닛 생성이 아니라 합쳐짐으로 센다(결과 `merged_data_units`, `data_units` metric 의 `merged`, 로그 `DATA_UNIT_MERGED`). 중복 판정은 primary 파일의 checksum 만 본다.
  - SDK 2026.2.16(SYN-7914): 업로드 content guard 가 스크립트가 든 텍스트·확장자와 시그니처가 다른 파일·실행 파일·민감 파일이 든 그룹을 전송 전에 제외하고 joblog 에 `UNSAFE_FILE_CONTENT`·`UNSAFE_FILES_EXCLUDED` 를 남긴다.
  - 사이의 나머지 버전은 학습·Serve·to_task·export·`plugin check` 변경이고, 업로드 경로 변경은 없다.

## [2.1.8] - 2026-12-02

### Fixed
- SMB 등 원격 스토리지를 소스로 쓰면 `argument should be a str or an os.PathLike object where __fspath__ returns a str, not 'SMBPath'` 로 실패하던 문제를 고친다 (SYN-8196). 원격 스토리지의 경로 객체(UPath)는 `os.PathLike` 가 아닌데 플러그인이 `Path(...)` 로 감쌌다. 이제 같은 입력이면 SMB 소스와 file_system 소스의 결과가 같다.
  - 확장자는 경로 객체의 `.suffix` 로 판별한다.
  - 원격 소스는 임시 디렉터리로 스트리밍 복사(8MB 청크)한 뒤 OpenCV 에 넘기고, 처리가 끝나면 지운다. file_system 소스는 지금처럼 복사 없이 그 경로를 쓴다.
  - 원격 소스를 한 번에 메모리로 읽던 종전 다운로드 분기(`_resolve_video_path`)를 없앴다. 그 분기는 임시 파일도 스토리지 안에 만들려 해 원격 소스에서 동작하지 않았다.
  - 원격 소스일 때 임시 디렉터리를 로컬 임시 디렉터리에 만든다. 종전 코드는 공유 스토리지 안에 `temp_video_frames` 를 만들고, 변환 결과를 그 경로 문자열로 쓰려 했다. file_system 소스는 지금처럼 소스 경로 아래에 만든다.

## [2.1.7] - 2026-11-13

### Fixed
- Ray 2.59.1 클러스터에서 실행 직후 실패하던 문제를 고친다. `synapse-sdk[all]==2026.2.10` 의 `[all]` extra 가 `ray[all]==2.50.0` 을 함께 설치하려 해 Ray 가 runtime env 생성 단계에서 `Changing the ray version is not allowed` 로 job 을 거부했다.
  - `requirements.txt` 를 `synapse-sdk==2026.2.10` 으로 바꾸고, `[all]` 중 업로드 경로가 실제로 쓰는 `openpyxl>=3.1.0`(Excel 메타데이터)만 명시한다. Ray 는 워커 이미지의 것을 쓰므로 Ray 2.50 · 2.59 클러스터 모두에서 동작한다.
  - SDK 버전은 그대로라 plugin 동작 변화는 없다.

## [2.1.6] - 2026-09-23

### Fixed
- `synapse-sdk` 의존성 `2026.2.8` → `2026.2.10` 업그레이드.
  - SDK 2026.2.10: 로컬 파일 upload가 기본 스토리지 조회 실패 또는 presigned 전송·확인 불완전 결과를 만나면 전체 입력을 traditional 경로로 재시도한다 (SYN-7665). plugin 자체 코드는 무변경이다.


## [2.1.5] - 2026-09-11

### Fixed
- `synapse-sdk` 의존성 `2026.2.6` → `2026.2.8` 업그레이드. plugin 자체 코드는 무변경 — 이미 `묶음 이름` 을 입력받아 데이터 유닛에 실어 보내고 있었고, 그것을 버리던 쪽이 SDK 였다.
  - SDK 2026.2.8: **묶음 이름(`group_name`)이 실제로 데이터 그룹이 된다** (SYN-7627). 종전에는 입력해도 `DataUnit.group` 이 `NULL` 이었다 — 전송 스텝이 유닛 페이로드를 새로 조립하면서 묶음 이름을 버렸고, 요청 모델이 그 키를 금지하고 있었다. 이제 두 전송 경로 모두에서 `groups` 가 실려 backend 가 `DataGroup` 을 만들고 유닛에 건다. 그 FK 가 묶음 할당(워크샵의 '작업 할당 단위')이 보는 유일한 키라, 묶음 모드 워크샵에서 작업·검수 배정이 비로소 동작한다.
  - 부수: 묶음 이름은 **전송 직전**에 붙어 organize 뒤에 엔트리를 교체하는 플러그인에서도 유지되고, 적용 건수가 job 로그에 남는다. `ui_schema` 의 `group_name` 은 publish 시 config 동기화가 기본으로 채워 준다.


## [2.1.4] - 2026-09-10

### Changed
- `synapse-sdk` 의존성 `2026.2.5` → `2026.2.6` 업그레이드. plugin 자체 동작 / 입출력 무변경.
  - SDK 2026.2.6: upload 액션이 스토리지 자격증명을 **세션 경계 안에서** 받는다 (SYN-7616). 종전에는 `with_configuration` 의 평문 설정을 써서 `credential_regime` 이 `none` 이 아닌 스토리지(SMB 공용/개인 인증 등)로는 업로드가 시작조차 되지 않았다 — 이제 그런 스토리지의 경로를 원본으로 쓸 수 있다. 원본 스토리지는 읽기 스코프(`purpose=read`)로 연다.
  - 부수: 원본·asset·Excel 메타데이터 경로를 열 때의 평문 설정 재조립이 사라졌고, `InitializeStep` 의 step 결과에서도 평문이 빠졌다.

## [2.1.3] - 2026-09-09

### Changed
- `synapse-sdk` 의존성 `2026.2.4` → `2026.2.5` 업그레이드. plugin 자체 동작 / 입출력 무변경.
  - SDK 2026.2.5: v1 `Storage.provider` 를 열린 계약(`str`)으로 바꿔 backend 가 새로 추가한 provider 코드(`smb` 등)를 응답 모델이 거부하지 않는다 (SYN-7613). 종전에는 `initialize` 단계에서 `1 validation error for Storage / provider` 로 즉시 실패했다. 더불어 `Storage.configuration` 미선언 키에 경고를 달아 유실 관측성을 확보했다 (SYN-7581).
  - upload 액션의 스토리지 획득 경로는 무변경이다 — `credential_regime` 이 `none` 이 아닌 스토리지(예: SMB 공용 인증)는 자격증명을 받지 못해 여전히 사용할 수 없다 (SYN-7614 후속 대상).

## [2.1.2] - 2026-09-09

### Changed
- `synapse-sdk` 의존성 `2026.1.174` → `2026.2.4` 업그레이드. plugin 자체 동작 / 입출력 무변경.
  - SDK 2026.2.4: Synology API error 119 재로그인에 1회 상한을 두고, 새 SID도 거부되면 `SynologySessionRefreshError`로 명시적으로 실패한다.

### Added
### Changed
### Fixed
### Removed

## [2.1.1] - 2026-08-24

### Changed
- SDK 핀 고정 — `requirements.txt` 의 `synapse-sdk[all]` → **`synapse-sdk[all]==2026.1.174`**.
  종전에는 버전이 없어 **agent env 를 빌드하는 시점의 최신 SDK** 가 깔렸다. 같은 플러그인
  릴리즈가 언제 배포됐는지에 따라 다른 SDK 로 돌았고, 그래서 재현이 안 됐다. 무엇이 깔릴지가
  이제 릴리즈에 적혀 있다.
  **플러그인 코드는 바뀌지 않았다.** 실제로 도는 SDK 가 달라지는 것도 아닐 수 있다 — 핀이
  없던 동안에도 최신이 깔렸다면 2026.1.174 였을 것이다. 이 릴리즈가 바꾸는 것은 **동작이
  아니라 재현성**이다.

### Fixed
- `config.yaml` 의 SDK 기본/샘플 action entrypoint 가 **해소되지 않는 경로**였다 —
  `.venv.lib.python3.12.site-packages.synapse_sdk.…`. 로컬 `.venv` 경로가 config 에 그대로
  커밋돼 있었다. 정상 모듈 경로(`synapse_sdk.…`)로 고친다.
- `add_task_data` action 이 **SDK 에서 사라진 모듈**(`synapse_sdk.plugins.actions.add_task_data`)
  을 가리켰다. 현행 이름 **`to_task`**(`synapse_sdk.plugins.actions.to_task.action.ToTaskAction`)
  로 바꾼다.
  본 플러그인 본체인 `upload`(`plugin.upload.UploadAction` + `extract_video_frames` 스텝)
  는 영향받지 않았다 — 깨져 있던 것은 함께 선언된 SDK 기본/샘플 action 들이다.

## [2.1.0] - 2026-04-22

- 이 플러그인의 CHANGELOG 는 여기서 시작한다. 그 이전 이력(2026-04-21 최초 커밋, LIG·KAL
  납품 태그)은 git log 와 태그를 본다.
