const { createApp, nextTick } = Vue;

const storage = {
  get(key, fallback) {
    const value = localStorage.getItem(key);
    return value === null ? fallback : value;
  },
  set(key, value) {
    localStorage.setItem(key, String(value));
  },
  remove(key) {
    localStorage.removeItem(key);
  },
};

["fam.scanRoot", "fam.trainingRoot", "fam.evaluationRoot", "fam.holdoutManifest"].forEach((key) => storage.remove(key));

const faceAlbumApp = createApp({
  data() {
    return {
      unlocked: storage.get("fam.unlocked", "0") === "1",
      calcDisplay: "0",
      calcButtons: ["C", "DEL", "/", "*", "7", "8", "9", "-", "4", "5", "6", "+", "1", "2", "3", ".", "0", "00", "(", ")", "="],
      status: null,
      scanPreflight: null,
      scanPreflightLoading: false,
      workbench: null,
      mixedClusters: [],
      reviewQueue: [],
      reviewQueueKind: storage.get("fam.reviewQueueKind", "all"),
      reviewQueueActive: storage.get("fam.reviewQueueActive", "0") === "1",
      reviewQueueCurrentId: storage.get("fam.reviewQueueCurrentId", ""),
      pendingFaceQueue: [],
      pendingFaceQueueKind: storage.get("fam.pendingFaceQueueKind", "all"),
      pendingFaceModelFilter: storage.get("fam.pendingFaceModelFilter", "all"),
      libraries: [],
      backups: [],
      faceModel: null,
      faceModelReadiness: null,
      faceModelClassificationGate: null,
      faceModelClassificationGateError: "",
      faceModelQualityPlan: null,
      faceModelQualityPlanError: "",
      faceModelQualityPlanExports: [],
      faceModelQualityPlanExportsError: "",
      faceModelRepairQueue: null,
      faceModelRepairQueueError: "",
      faceModelReviewTodo: null,
      faceModelReviewTodoError: "",
      faceModelReviewTodoExports: [],
      faceModelReviewTodoExportsError: "",
      faceModelReviewProgress: null,
      faceModelReviewProgressError: "",
      faceModelReviewProgressExports: [],
      faceModelReviewProgressExportsError: "",
      faceModelConfusions: null,
      faceModelConfusionReportExports: [],
      faceModelConfusionReportExportsError: "",
      faceModelConfusionDecisionExports: [],
      faceModelConfusionDecisionApplyCandidate: null,
      faceModelConfusionDecisionApplyPreview: null,
      faceModelConfusionDecisionApplyError: "",
      faceModelConfusionDecisionExportsError: "",
      faceModelReviewDirty: storage.get("fam.faceModelReviewDirty", "0") === "1",
      faceModelReviewLastAction: storage.get("fam.faceModelReviewLastAction", ""),
      faceModelVersions: [],
      faceModelEvents: [],
      faceModelVersionDetail: null,
      faceModelVersionLoading: false,
      restoreModelVersion: storage.get("fam.restoreModelVersion", ""),
      classifierVersions: [],
      classifierEvents: [],
      classifierVersionDetail: null,
      classifierVersionLoading: false,
      restoreClassifierVersion: storage.get("fam.restoreClassifierVersion", ""),
      latestTrainingRun: null,
      latestTrainingProgress: null,
      latestTrainingSampleSummary: null,
      latestTrainingEvents: [],
      latestTrainingLock: null,
      latestTrainingRecentRuns: [],
      latestTrainingLog: null,
      trainingPreflight: null,
      evaluationReports: [],
      evaluationComparisonReports: [],
      calibrationReports: [],
      holdoutReports: [],
      evaluationBaseline: storage.get("fam.evaluationBaseline", ""),
      evaluationCandidate: storage.get("fam.evaluationCandidate", ""),
      pendingFaceModelExportTaskId: storage.get("fam.pendingFaceModelExportTaskId", ""),
      pendingClassifierTaskId: storage.get("fam.pendingClassifierTaskId", ""),
      pendingEvaluationTaskId: storage.get("fam.pendingEvaluationTaskId", ""),
      pendingCalibrationTaskId: storage.get("fam.pendingCalibrationTaskId", ""),
      evaluationComparison: null,
      trainingRoot: "",
      trainingAssignMode: storage.get("fam.trainingAssignMode", "dominant"),
      trainingMaxFiles: storage.get("fam.trainingMaxFiles", ""),
      trainingSafeMode: storage.get("fam.trainingSafeMode", "0") === "1",
      evaluationRoot: "",
      evaluationMaxFiles: storage.get("fam.evaluationMaxFiles", ""),
      evaluationModelVersion: storage.get("fam.evaluationModelVersion", "current"),
      holdoutManifest: "",
      holdoutSourceMaxFiles: storage.get("fam.holdoutSourceMaxFiles", ""),
      holdoutRatio: storage.get("fam.holdoutRatio", "0.1"),
      holdoutPerPerson: storage.get("fam.holdoutPerPerson", "2"),
      classifierType: storage.get("fam.classifierType", "sgd-logistic"),
      clusters: [],
      clusterDetail: null,
      similarClusters: [],
      similarLoading: false,
      operations: [],
      operationLog: [],
      operationLogTotal: 0,
      taskErrors: [],
      taskErrorTotal: 0,
      systemDiagnostics: null,
      currentClusterId: storage.get("fam.currentCluster", "unclassified"),
      faces: [],
      total: 0,
      page: Number(storage.get("fam.page", "1")),
      perPage: 80,
      search: storage.get("fam.search", ""),
      scanRoot: "",
      galleryMode: storage.get("fam.galleryMode", "face"),
      qualityFilter: storage.get("fam.qualityFilter", "all"),
      loading: false,
      task: null,
      selectedIds: [],
      lastSelectedIndex: null,
      moveTarget: "unclassified",
      mergeTargetId: "",
      selectionBox: null,
      dragStart: null,
      isDragging: false,
      pollTimer: null,
      eventSource: null,
      lastRefreshedTaskId: null,
      wizardVisible: false,
      libraryDialogVisible: false,
      operationLogVisible: false,
      taskErrorDialogVisible: false,
      mixedDialogVisible: false,
      reviewQueueDialogVisible: false,
      pendingFaceQueueDialogVisible: false,
      faceModelConfusionDialogVisible: false,
      faceModelConfusionFilter: storage.get("fam.faceModelConfusionFilter", "unreviewed"),
      faceModelConfusionSuggestionFilter: storage.get("fam.faceModelConfusionSuggestionFilter", "all"),
      faceModelTargetConfusionKey: storage.get("fam.faceModelTargetConfusionKey", ""),
      evaluationReportDialogVisible: false,
      evaluationReportLoading: false,
      evaluationReportDetail: null,
      renameDialogVisible: false,
      renameName: "",
      renameOptions: [],
      renameOptionsLoading: false,
      renameBusy: false,
      assignDialogVisible: false,
      assignFace: null,
      assignTarget: "unclassified",
      assignCreateNew: false,
      assignNewName: "",
      assignSuggestion: null,
      assignFromPendingQueue: false,
      pendingFaceReviewActive: false,
      pendingFaceReviewDoneIds: [],
      pendingFaceCurrentId: "",
      pendingFaceAutoNext: storage.get("fam.pendingFaceAutoNext", "1") === "1",
      assignBusy: false,
      directoryDialogVisible: false,
      directoryTarget: "scanRoot",
      directoryPath: "",
      directoryParent: null,
      directoryChildren: [],
      directoryError: "",
      directoryLoading: false,
      directoryRequestId: 0,
      newLibrary: { name: "", path: "", enabled: false },
      safetyBusy: false,
      faceModelBusy: false,
      classificationGateBusy: false,
      faceModelQualityPlanBusy: false,
      qualityPlanExportBusy: false,
      qualityPlanExportsBusy: false,
      faceModelRepairQueueBusy: false,
      faceModelReviewTodoBusy: false,
      reviewTodoExportBusy: false,
      reviewTodoExportsBusy: false,
      reviewProgressBusy: false,
      reviewProgressExportBusy: false,
      reviewProgressExportsBusy: false,
      repairQueuePrimaryPreviewBusy: false,
      repairQueuePrimaryActionBusy: false,
      repairQueueExportBusy: false,
      confusionReportBusy: false,
      confusionReportExportsBusy: false,
      confusionDecisionTemplateBusy: false,
      confusionDecisionExportsBusy: false,
      confusionDecisionApplyBusy: false,
      nextReviewPackBusy: false,
      nextReviewKitBusy: false,
      aliasGroupReviewBusy: false,
      aliasGroupMergePreviewBusy: false,
      aliasGroupMergeBusy: false,
      trainingBusy: false,
      trainingPreflightBusy: false,
      systemDiagnosticsBusy: false,
      classifierBusy: false,
      evaluationBusy: false,
      evaluationCompareBusy: false,
      calibrationBusy: false,
      holdoutBusy: false,
    };
  },
  computed: {
    currentCluster() {
      if (this.currentClusterId === "all") {
        return { id: "all", name: "全部人脸", face_count: this.status?.faces || 0, image_count: this.status?.images || 0, video_count: this.status?.videos || 0 };
      }
      return this.clusters.find((item) => String(item.id) === String(this.currentClusterId)) || this.clusters[0] || null;
    },
    totalPages() {
      return Math.max(1, Math.ceil(this.total / this.perPage));
    },
    selectedCount() {
      return this.selectedIds.length;
    },
    canMove() {
      return this.selectedIds.length > 0;
    },
    numericCurrentClusterId() {
      const value = Number(this.currentClusterId);
      return Number.isFinite(value) ? value : null;
    },
    mergeOptions() {
      return this.clusters.filter((cluster) => cluster.id !== "unclassified" && String(cluster.id) !== String(this.currentClusterId));
    },
    mergePickerOptions() {
      return this.renameOptions.filter((item) => String(item.id) !== String(this.currentClusterId));
    },
    latestUndoableId() {
      const operation = this.operations.find((item) => !item.undone_at);
      return operation ? operation.id : null;
    },
    taskHasErrors() {
      return Number(this.task?.errors || 0) > 0;
    },
    isCurrentConfirmed() {
      return this.currentCluster?.review_status === "confirmed";
    },
    reviewQueueTitle() {
      const labels = {
        high: "高置信待确认人物",
        low: "低置信待排查人物",
        all: "待确认人物",
      };
      return labels[this.reviewQueueKind] || labels.all;
    },
    pendingFaceQueueTitle() {
      const labels = {
        all: "待确认人脸",
        unclassified: "未分类人脸",
        high: "高质量待确认人脸",
        low: "低质量待排查人脸",
      };
      return labels[this.pendingFaceQueueKind] || labels.all;
    },
    reviewQueueIndex() {
      if (!this.reviewQueueActive || !this.numericCurrentClusterId) {
        return -1;
      }
      return this.reviewQueue.findIndex((cluster) => Number(cluster.id) === Number(this.numericCurrentClusterId));
    },
    reviewQueueProgress() {
      if (!this.reviewQueueActive) {
        return "";
      }
      if (!this.reviewQueue.length) {
        return "队列已完成";
      }
      if (this.reviewQueueIndex < 0) {
        return `${this.formatNumber(this.reviewQueue.length)} 人物`;
      }
      return `${this.reviewQueueIndex + 1} / ${this.reviewQueue.length}`;
    },
    scanPreflightLine() {
      if (!this.scanPreflight) {
        return "";
      }
      const limited = this.scanPreflight.limited ? " · 已到预检上限" : "";
      return `${this.formatNumber(this.scanPreflight.total_media)} 媒体 · ${this.formatNumber(this.scanPreflight.images)} 图片 · ${this.formatNumber(this.scanPreflight.videos)} 视频 · ${this.formatBytes(this.scanPreflight.size_bytes)}${limited}`;
    },
    statusLine() {
      if (!this.status) {
        return "正在读取本地状态";
      }
      const cuda = this.status.face_engine?.gpu ? "CUDA 可用" : "本地 CPU";
      return `${cuda} · ${this.formatNumber(this.status.media)} 媒体 · ${this.formatNumber(this.status.faces)} 人脸 · ${this.formatNumber(this.status.clusters)} 人物`;
    },
    systemDiagnosticsCurrentPort() {
      const selected = this.systemDiagnostics?.selected_port;
      return (this.systemDiagnostics?.ports || []).find((item) => Number(item.port) === Number(selected)) || null;
    },
    systemDiagnosticsRuntime() {
      return this.systemDiagnostics?.server_info_runtime || {};
    },
    systemDiagnosticsStateClass() {
      if (!this.systemDiagnostics) {
        return "missing";
      }
      const runtimeState = this.systemDiagnosticsRuntime?.current_state || "";
      if (runtimeState === "current_ready" || this.systemDiagnosticsRuntime?.current) {
        return "current";
      }
      if (runtimeState === "missing" || !this.systemDiagnostics?.server_info_exists) {
        return "missing";
      }
      return "stale";
    },
    systemDiagnosticsStateText() {
      if (!this.systemDiagnostics) {
        return "未读取";
      }
      const runtimeState = this.systemDiagnosticsRuntime?.current_state || "";
      if (runtimeState === "current_ready" || this.systemDiagnosticsRuntime?.current) {
        return "可访问";
      }
      if (runtimeState === "missing" || !this.systemDiagnostics?.server_info_exists) {
        return "无启动记录";
      }
      if (runtimeState === "stale_or_stopped") {
        return "已停止";
      }
      return "需检查";
    },
    systemDiagnosticsSummary() {
      if (!this.systemDiagnostics) {
        return "点击刷新读取本机启动状态";
      }
      const info = this.systemDiagnostics.server_info || {};
      const url = this.systemDiagnostics.selected_url || info.url || "-";
      const runtime = this.systemDiagnosticsRuntime || {};
      const pid = runtime.expected_pid || info.pid || this.systemDiagnostics.process?.pid || "-";
      const state = runtime.current_state || info.status || "-";
      const message = runtime.message ? ` · ${runtime.message}` : "";
      return `${url} · PID ${pid} · ${state}${message}`;
    },
    systemDiagnosticsPortRows() {
      return this.systemDiagnostics?.ports || [];
    },
    systemDiagnosticsPortCheckLines() {
      const checks = this.systemDiagnostics?.server_info?.port_checks || [];
      return checks.slice(-3).map((item) => {
        const port = item.port || "-";
        const bind = item.bind_test || "-";
        const action = item.action || "-";
        return `${port} · ${bind} · ${action}`;
      });
    },
    systemDiagnosticsLogLines() {
      const logs = this.systemDiagnostics?.recent_logs || [];
      return logs.slice(0, 2).map((log) => {
        const lines = String(log.tail || "").split(/\r?\n/).filter(Boolean).slice(-2).join(" / ");
        const suffix = lines ? ` · ${lines}` : "";
        return `${log.name} · ${this.formatBytes(log.size || 0)}${suffix}`;
      });
    },
    faceModelActionText() {
      if (!this.faceModel?.exists) {
        return "生成特征索引";
      }
      return this.faceModel.needs_update ? "更新特征索引" : "重新生成索引";
    },
    faceModelStateClass() {
      if (!this.faceModel?.exists) {
        return "missing";
      }
      return this.faceModel.needs_update ? "stale" : "current";
    },
    faceModelStateText() {
      if (!this.faceModel?.exists) {
        return "未生成";
      }
      return this.faceModel.needs_update ? "需要更新" : "已是最新";
    },
    faceModelSummary() {
      if (!this.faceModel?.exists) {
        const dbPeople = this.formatNumber(this.faceModel?.db_person_count || 0);
        const dbFaces = this.formatNumber(this.faceModel?.db_face_count || 0);
        return `可导出 ${dbPeople} 人物 · ${dbFaces} 人脸`;
      }
      const people = this.formatNumber(this.faceModel?.person_count || 0);
      const faces = this.formatNumber(this.faceModel?.source_face_count || 0);
      const prototypes = this.faceModel?.prototype_count ? ` · ${this.formatNumber(this.faceModel.prototype_count)} prototype` : "";
      const classifier = this.faceModel?.classifier?.usable
        ? " · 分类器"
        : (this.faceModel?.classifier?.exists ? " · 分类器需重训" : "");
      return `${people} 人物 · ${faces} 人脸 · ${this.faceModel?.vector_dim || 512} 维${prototypes}${classifier}`;
    },
    faceModelSourceLine() {
      if (!this.faceModel?.exists) {
        return "";
      }
      const mode = this.faceModel?.source_mode === "training-run" ? "训练批次隔离" : "数据库当前标签";
      const runId = this.faceModel?.source_run_id ? ` · run ${this.shortRunId(this.faceModel.source_run_id)}` : "";
      const sourceStats = this.faceModel?.index_source_stats || {};
      const faces = sourceStats.face_count != null ? ` · 来源样本 ${this.formatNumber(sourceStats.face_count)} 人脸` : "";
      return `来源 ${mode}${runId}${faces}`;
    },
    faceModelEventLines() {
      const actionLabels = {
        export_face_index: "导出索引",
        apply_calibration: "应用校准",
        restore_face_index_version: "恢复版本",
        version_snapshot: "历史快照",
      };
      return (this.faceModelEvents || []).slice(0, 5).map((event) => {
        const action = actionLabels[event.action] || event.action || "模型操作";
        const from = event.previous_model_version ? this.shortModelVersion(event.previous_model_version) : "--";
        const to = event.model_version ? this.shortModelVersion(event.model_version) : "--";
        const pieces = [`${action} ${from} → ${to}`];
        if (event.source_mode) {
          pieces.push(event.source_mode === "training-run" ? "训练来源" : "数据库来源");
        }
        if (event.calibration_report) {
          pieces.push("校准报告");
        }
        const indexHash = event.index_sha256 || event.integrity?.index?.sha256 || "";
        if (indexHash) {
          pieces.push(`idx ${this.shortHash(indexHash)}`);
        }
        if (event.validation && event.validation.ok === false) {
          pieces.push("结构异常");
        }
        const state = event.evidence_state?.label || event.quality_gate?.status || "";
        if (state) {
          pieces.push(state);
        }
        if (event.classifier_will_be_stale) {
          pieces.push("分类器会过期");
        } else if (event.classifier_compatible_after_restore) {
          pieces.push("分类器兼容");
        }
        if (event.recommended_classifier_version) {
          pieces.push(`匹配分类器 ${this.shortModelVersion(event.recommended_classifier_version)}`);
        }
        if (event.created_at) {
          pieces.push(this.formatTime(event.created_at));
        }
        return pieces.join(" · ");
      });
    },
    classifierEventLines() {
      const actionLabels = {
        export_lightweight_classifier: "训练分类器",
        restore_lightweight_classifier_version: "恢复分类器",
        version_snapshot: "历史快照",
      };
      return (this.classifierEvents || []).slice(0, 4).map((event) => {
        const action = actionLabels[event.action] || event.action || "分类器操作";
        const from = event.previous_classifier_version ? this.shortModelVersion(event.previous_classifier_version) : "--";
        const to = event.classifier_version ? this.shortModelVersion(event.classifier_version) : "--";
        const pieces = [`${action} ${from} → ${to}`];
        if (event.model_type) {
          pieces.push(event.model_type);
        }
        if (event.classifier_sha256) {
          pieces.push(`clf ${this.shortHash(event.classifier_sha256)}`);
        }
        if (event.validation_ok === false) {
          pieces.push("结构异常");
        }
        if (event.compatibility_reason && event.compatibility_reason !== "compatible") {
          pieces.push(event.compatibility_reason);
        }
        if (event.created_at) {
          pieces.push(this.formatTime(event.created_at));
        }
        return pieces.join(" · ");
      });
    },
    faceModelReadinessStateClass() {
      const state = this.faceModelReadiness?.state || "missing";
      if (state === "ready") return "current";
      if (state === "watch" || state === "needs_review") return "stale";
      return "missing";
    },
    faceModelReadinessStateText() {
      return this.faceModelReadiness?.label || "读取中";
    },
    faceModelReadinessSummary() {
      if (!this.faceModelReadiness) {
        return "正在汇总索引、混淆和评估证据";
      }
      const blockers = Number(this.faceModelReadiness.blocker_count || 0);
      const warnings = Number(this.faceModelReadiness.warning_count || 0);
      const version = this.faceModelReadiness.model?.model_version ? ` · ${this.shortModelVersion(this.faceModelReadiness.model.model_version)}` : "";
      if (!blockers && !warnings) {
        return `证据通过${version}`;
      }
      return `阻断 ${this.formatNumber(blockers)} · 提醒 ${this.formatNumber(warnings)}${version}`;
    },
    faceModelReadinessLines() {
      if (!this.faceModelReadiness) {
        return [];
      }
      const blockers = Array.isArray(this.faceModelReadiness.blockers) ? this.faceModelReadiness.blockers : [];
      const warnings = Array.isArray(this.faceModelReadiness.warnings) ? this.faceModelReadiness.warnings : [];
      const lines = [];
      for (const item of blockers.slice(0, 2)) {
        lines.push(`阻断 ${item.title}${item.detail ? " · " + item.detail : ""}`);
      }
      for (const item of warnings.slice(0, Math.max(0, 3 - lines.length))) {
        lines.push(`提醒 ${item.title}${item.detail ? " · " + item.detail : ""}`);
      }
      const primary = this.faceModelReadinessPrimaryAction;
      if (primary && lines.length < 4) {
        lines.push(this.faceModelPrimaryActionLine(primary));
        const preflight = primary.restore_preflight || null;
        if (preflight && lines.length < 4) {
          if (preflight.ok) {
            lines.push(`恢复预检 OK · ${this.shortModelVersion(preflight.previous_model_version)} -> ${this.shortModelVersion(preflight.restored_model_version)} · ${this.formatNumber(preflight.prototype_count || 0)} prototype`);
          } else {
            lines.push(`恢复预检异常 · ${preflight.error || preflight.reason || "请打开版本详情"}`);
          }
        }
        const classifierLine = preflight ? this.classifierRestorePreviewLine(preflight.classifier_restore_preview) : "";
        if (classifierLine && lines.length < 5) {
          lines.push(classifierLine);
        }
      }
      return lines;
    },
    faceModelRepairPlanItems() {
      const items = Array.isArray(this.faceModelReadiness?.repair_plan) ? this.faceModelReadiness.repair_plan : [];
      return items.slice(0, 4);
    },
    faceModelRepairPlanStateLabel() {
      return {
        current: "当前",
        todo: "待处理",
        blocked: "受阻",
        done: "完成",
      };
    },
    faceModelRepairPlanEvidenceLines() {
      return (item) => {
        const evidence = item?.evidence || {};
        if (item?.code === "strict_holdout_source") {
          const summary = evidence.strict_candidates || {};
          const candidates = Array.isArray(summary.items) ? summary.items : [];
          const count = Number(summary.count || candidates.length || 0);
          if (!count) {
            return ["严格候选：暂无已排除当前 holdout 的历史版本"];
          }
          const first = candidates[0] || {};
          const pieces = [
            `严格候选 ${this.formatNumber(count)} 个`,
            this.shortModelVersion(first.model_version),
            first.quality_gate || "no gate",
          ];
          if (first.accuracy !== null && first.accuracy !== undefined) {
            pieces.push(`准确 ${this.formatPercent(first.accuracy)}`);
          }
          if (first.misidentify_rate !== null && first.misidentify_rate !== undefined) {
            pieces.push(`误识别 ${this.formatPercent(first.misidentify_rate)}`);
          }
          if (first.comparison_verdict) {
            pieces.push(first.comparison_verdict);
          }
          if (first.evidence_blocking) {
            pieces.push("不建议直接恢复");
          }
          const lines = [pieces.join(" · ")];
          if (evidence.recommended_training_root) {
            lines.push(`预检重训根目录 · ${evidence.recommended_training_root}`);
          }
          return lines;
        }
        if (item?.code === "hold_calibration") {
          const pieces = [];
          if (evidence.threshold !== null && evidence.threshold !== undefined) pieces.push(`阈值 ${evidence.threshold}`);
          if (evidence.margin !== null && evidence.margin !== undefined) pieces.push(`margin ${evidence.margin}`);
          if (evidence.accuracy !== null && evidence.accuracy !== undefined) pieces.push(`准确 ${this.formatPercent(evidence.accuracy)}`);
          if (evidence.misidentify_rate !== null && evidence.misidentify_rate !== undefined) pieces.push(`误识别 ${this.formatPercent(evidence.misidentify_rate)}`);
          const lines = pieces.length ? [pieces.join(" · ")] : [];
          const hard = evidence.hard_negative_candidate || null;
          if (hard && typeof hard === "object") {
            const hardPieces = [];
            if (hard.wrong !== null && hard.wrong !== undefined) hardPieces.push(`误识别 ${this.formatNumber(hard.wrong)}`);
            if (hard.unknown_rate !== null && hard.unknown_rate !== undefined) hardPieces.push(`unknown ${this.formatPercent(hard.unknown_rate)}`);
            if (hard.threshold_count !== null && hard.threshold_count !== undefined) hardPieces.push(`个人阈值 ${this.formatNumber(hard.threshold_count)}`);
            if (hardPieces.length) lines.push(`hard negative 候选 · ${hardPieces.join(" · ")}`);
          }
          return lines;
        }
        return [];
      };
    },
    faceModelReadinessPrimaryAction() {
      const repairPrimary = this.faceModelRepairQueue?.primary_action;
      const repairAction = this.normalizeFaceModelPrimaryAction(repairPrimary, "repair_queue");
      if (repairAction) {
        return repairAction;
      }
      const readinessPrimary = this.normalizeFaceModelPrimaryAction(this.faceModelReadiness?.primary_action, "readiness");
      if (readinessPrimary) {
        return readinessPrimary;
      }
      const actions = Array.isArray(this.faceModelReadiness?.actions) ? this.faceModelReadiness.actions : [];
      const priority = [
        "restore_baseline",
        "review_confusions",
        "review_comparison",
        "export_index",
        "improve_training_samples",
        "run_evaluation",
        "rerun_evaluation",
        "run_calibration",
        "rerun_calibration",
        "train_classifier",
      ];
      const action = priority.map((code) => actions.find((item) => item.code === code)).find(Boolean);
      if (!action) {
        return null;
      }
      return this.normalizeFaceModelPrimaryAction(action, "readiness");
    },
    faceModelQualityPlanStateClass() {
      if (this.faceModelQualityPlanError) {
        return "missing";
      }
      if (!this.faceModelQualityPlan) {
        return "missing";
      }
      if (this.faceModelQualityPlan.safe_for_blind_auto_classification) {
        return "current";
      }
      const state = this.faceModelQualityPlan.state || "";
      if (state === "needs_review" || state === "watch") {
        return "stale";
      }
      return "missing";
    },
    faceModelQualityPlanStateText() {
      if (this.faceModelQualityPlanError) {
        return "读取失败";
      }
      if (!this.faceModelQualityPlan) {
        return "读取中";
      }
      if (this.faceModelQualityPlan.safe_for_blind_auto_classification) {
        return "可自动归类";
      }
      return this.faceModelQualityPlan.label || "需要处理";
    },
    faceModelClassificationGateLine() {
      if (this.faceModelClassificationGateError) {
        return this.faceModelClassificationGateError;
      }
      const gate = this.faceModelClassificationGate;
      if (!gate) {
        return this.classificationGateBusy ? "Loading classification gate" : "";
      }
      const state = gate.safe_for_blind_auto_classification ? "auto classification allowed" : "manifest preview only by default";
      const evaluation = gate.evaluation_gate || "no evaluation gate";
      const blockers = this.formatNumber(gate.blocker_count || 0);
      const action = Array.isArray(gate.next_actions) && gate.next_actions.length ? ` / next ${gate.next_actions[0].code || gate.next_actions[0].label}` : "";
      return `Classification gate: ${state} / evaluation ${evaluation} / blockers ${blockers}${action}`;
    },
    faceModelQualityPlanSummary() {
      if (this.faceModelQualityPlanError) {
        return this.faceModelQualityPlanError;
      }
      if (!this.faceModelQualityPlan) {
        return "正在读取质量门禁计划";
      }
      const summary = this.faceModelQualityPlan.summary || {};
      const gate = summary.evaluation_gate || "no gate";
      const report = summary.evaluation_report || "no report";
      const blockers = this.formatNumber(summary.blocker_count || 0);
      return `评估 ${gate} · 阻断 ${blockers} · ${report}`;
    },
    faceModelRepairQueueSummary() {
      if (this.faceModelRepairQueueError) {
        return this.faceModelRepairQueueError;
      }
      if (!this.faceModelRepairQueue) {
        return this.faceModelRepairQueueBusy ? "正在读取修复队列" : "";
      }
      const summary = this.faceModelRepairQueue.summary || {};
      if (this.faceModelRepairQueue.safe_for_blind_auto_classification) {
        return "修复队列完成 · 当前证据允许自动归类";
      }
      const current = this.faceModelRepairQueue.current_step || summary.current_step || "pending";
      const steps = this.formatNumber(this.faceModelRepairQueue.step_count || summary.step_count || 0);
      const remaining = this.formatNumber(summary.remaining_confusions || 0);
      const aliases = this.formatNumber(summary.pending_alias_pair_count || 0);
      return `修复队列 ${steps} 步 · 当前 ${current} · 混淆 ${remaining} · 别名待处理 ${aliases}`;
    },
    faceModelConfusionReviewConsistency() {
      const sources = [
        this.faceModelRepairQueue?.confusion_review_consistency,
        this.faceModelQualityPlan?.confusion_review_consistency,
        this.faceModelReviewTodo?.confusion_review_consistency,
        this.faceModelReviewProgress?.confusion_review_consistency,
      ];
      return sources.find((item) => item && typeof item === "object") || {};
    },
    faceModelConfusionReviewConsistencyLine() {
      const consistency = this.faceModelConfusionReviewConsistency;
      if (!consistency.format && consistency.ok === undefined) {
        return "";
      }
      const conflicts = Number(consistency.consistency_conflict_count || 0);
      const rows = this.formatNumber(consistency.review_row_count || 0);
      const current = consistency.current_model_version || "current";
      if (conflicts) {
        return `Review graph conflict: ${this.formatNumber(conflicts)} same_person/distinct contradiction(s) / rows ${rows} / model ${current}`;
      }
      const versions = Array.isArray(consistency.effective_versions) ? consistency.effective_versions.length : 0;
      return `Review graph OK / rows ${rows} / effective versions ${this.formatNumber(versions)} / model ${current}`;
    },
    faceModelConfusionReviewConsistencyClass() {
      const conflicts = Number(this.faceModelConfusionReviewConsistency.consistency_conflict_count || 0);
      return conflicts ? "confusion-consistency-warning" : "confusion-consistency-ok";
    },
    faceModelConfusionReviewConsistencyConflictLines() {
      const consistency = this.faceModelConfusionReviewConsistency;
      const conflicts = Array.isArray(consistency.top_conflicts)
        ? consistency.top_conflicts
        : (Array.isArray(consistency.consistency_conflicts) ? consistency.consistency_conflicts : []);
      return conflicts.slice(0, 3).map((item) => {
        const left = item.left_cluster_id || item.distinct_edge?.left_cluster_id || "-";
        const right = item.right_cluster_id || item.distinct_edge?.right_cluster_id || "-";
        const count = item.component_cluster_id_count || (Array.isArray(item.component_cluster_ids) ? item.component_cluster_ids.length : 0);
        return `Conflict ${left} -> ${right} / component ${this.formatNumber(count)} / ${item.model_version || "generic"}`;
      });
    },
    faceModelReviewTodoSummary() {
      if (this.faceModelReviewTodoError) {
        return this.faceModelReviewTodoError;
      }
      if (!this.faceModelReviewTodo) {
        return this.faceModelReviewTodoBusy ? "Loading review todo" : "";
      }
      const summary = this.faceModelReviewTodo.summary || {};
      if (this.faceModelReviewTodo.safe_for_blind_auto_classification) {
        return "Review todo: quality gate is ready";
      }
      const step = summary.current_step || this.faceModelReviewTodo.current_step?.code || "pending";
      const high = this.formatNumber(summary.high_remaining || 0);
      const aliases = this.formatNumber(summary.pending_alias_pair_count || 0);
      const action = summary.primary_action_label || summary.primary_action_code || "manual review";
      return `Review todo: ${step} / high ${high} / alias pairs ${aliases} / ${action}`;
    },
    faceModelReviewTodoNextLine() {
      const todo = this.faceModelReviewTodo || {};
      const next = todo.next_review || {};
      if (!next.type || next.type === "none") {
        return "";
      }
      if (next.type === "alias_group") {
        const members = this.formatNumber(next.member_count || 0);
        const pending = this.formatNumber(next.pending_pair_count || 0);
        const pair = next.next_pair || {};
        const left = pair.left_name || pair.left_cluster_id || "-";
        const right = pair.right_name || pair.right_cluster_id || "-";
        const link = next.review_url || pair.review_url ? " / review link ready" : "";
        return `Next alias group: ${next.canonical || next.target_name || "-"} / members ${members} / pending ${pending} / ${left} -> ${right}${link}`;
      }
      const pair = next.pair || {};
      const left = pair.left_name || pair.left_cluster_id || "-";
      const right = pair.right_name || pair.right_cluster_id || "-";
      return `Next confusion: ${left} -> ${right} / ${next.risk || "risk"} / ${next.suggestion_label || next.suggestion_code || "review"}`;
    },
    faceModelReviewTodoSafetyLine() {
      const preview = this.faceModelReviewTodo?.primary_action_preview || {};
      if (!preview.action_code) {
        return "";
      }
      const parts = [];
      parts.push(preview.will_write_database_if_executed ? "execution writes local DB" : "read-only action");
      parts.push(preview.will_create_backup_if_executed ? "backup before execution" : "no backup needed for preview");
      if (preview.original_media_untouched_if_executed) {
        parts.push("original media untouched");
      }
      if (preview.execution?.requires_confirmation) {
        parts.push("human confirmation required");
      }
      if (preview.queue_fingerprint) {
        parts.push(`fingerprint ${this.shortHash(preview.queue_fingerprint)}`);
      }
      return parts.join(" / ");
    },
    faceModelReviewDecisionWorkflowLines() {
      const workflow = this.faceModelReviewTodo?.decision_workflow || this.faceModelReviewProgress?.decision_workflow || {};
      const commands = Array.isArray(workflow.commands) ? workflow.commands : [];
      if (!commands.length) {
        return [];
      }
      const target = workflow.target_label ? `Target: ${workflow.target_label}` : "Target: next review item";
      const safety = workflow.will_write_database_only_on_apply
        ? "Only the final apply step writes SQLite; dry-run and pack/template steps are read-only."
        : "Workflow is read-only.";
      return [target, safety, ...commands.slice(0, 4).map((command) => `Command: ${command}`)];
    },
    faceModelReviewTodoChecklistLines() {
      const items = Array.isArray(this.faceModelReviewTodo?.operator_checklist) ? this.faceModelReviewTodo.operator_checklist : [];
      return items.slice(0, 4).map((item) => `${item.status || "todo"}: ${item.text || item.code || ""}`);
    },
    faceModelReviewTodoReviewUrl() {
      const next = this.faceModelReviewTodo?.next_review || {};
      const pair = next.next_pair || next.pair || {};
      return next.review_url || pair.review_url || next.target_url || "";
    },
    faceModelReviewTodoExportItems() {
      return Array.isArray(this.faceModelReviewTodoExports) ? this.faceModelReviewTodoExports.slice(0, 3) : [];
    },
    faceModelReviewTodoExportSummary() {
      if (this.faceModelReviewTodoExportsError) {
        return this.faceModelReviewTodoExportsError;
      }
      const count = this.faceModelReviewTodoExportItems.length;
      if (!count) {
        return this.reviewTodoExportsBusy ? "Loading review todo snapshots" : "";
      }
      return `Review todo snapshots ${this.formatNumber(count)}`;
    },
    faceModelReviewTodoExportDeltaLine() {
      return (item) => {
        const delta = item?.previous_delta || null;
        if (!delta?.previous_name) {
          return "";
        }
        const parts = [];
        if (delta.remaining_confusions_delta !== null && delta.remaining_confusions_delta !== undefined) {
          parts.push(`confusions ${this.formatSignedNumber(delta.remaining_confusions_delta)}`);
        }
        if (delta.pending_alias_pair_delta !== null && delta.pending_alias_pair_delta !== undefined) {
          parts.push(`alias pairs ${this.formatSignedNumber(delta.pending_alias_pair_delta)}`);
        }
        if (delta.next_review_changed) {
          parts.push("next changed");
        }
        parts.push(delta.queue_fingerprint_changed ? "fingerprint changed" : "fingerprint same");
        return parts.join(" / ");
      };
    },
    faceModelReviewProgressLine() {
      if (this.faceModelReviewProgressError) {
        return this.faceModelReviewProgressError;
      }
      const progress = this.faceModelReviewProgress || {};
      const records = progress.review_records || {};
      if (!records.ok && records.error) {
        return `Review progress read failed: ${records.error}`;
      }
      if (!progress.format) {
        return this.reviewProgressBusy ? "Loading review progress" : "";
      }
      const same = Number(records.current_model_by_decision?.same_person || 0);
      const distinct = Number(records.current_model_by_decision?.distinct || 0);
      const remaining = Number(progress.summary?.remaining_confusions || 0);
      const aliases = Number(progress.summary?.pending_alias_pair_count || 0);
      return `Review progress: current model ${this.formatNumber(same + distinct)} reviewed / same ${this.formatNumber(same)} / distinct ${this.formatNumber(distinct)} / remaining ${this.formatNumber(remaining)} / alias pairs ${this.formatNumber(aliases)}`;
    },
    faceModelReviewProgressExportItems() {
      const direct = Array.isArray(this.faceModelReviewProgressExports) ? this.faceModelReviewProgressExports : [];
      if (direct.length) {
        return direct.slice(0, 3);
      }
      const embedded = this.faceModelReviewProgress?.review_progress_snapshots?.exports;
      return Array.isArray(embedded) ? embedded.slice(0, 3) : [];
    },
    faceModelReviewProgressExportSummary() {
      if (this.faceModelReviewProgressExportsError) {
        return this.faceModelReviewProgressExportsError;
      }
      const count = this.faceModelReviewProgressExportItems.length;
      if (!count) {
        return this.reviewProgressExportsBusy ? "Loading review progress snapshots" : "";
      }
      return `Review progress snapshots ${this.formatNumber(count)}`;
    },
    faceModelReviewProgressExportDeltaLine() {
      return (item) => {
        const delta = item?.previous_delta || null;
        if (!delta?.previous_name) {
          return "";
        }
        const parts = [];
        if (delta.current_model_review_total_delta !== null && delta.current_model_review_total_delta !== undefined) {
          parts.push(`reviewed ${this.formatSignedNumber(delta.current_model_review_total_delta)}`);
        }
        if (delta.remaining_confusions_delta !== null && delta.remaining_confusions_delta !== undefined) {
          parts.push(`confusions ${this.formatSignedNumber(delta.remaining_confusions_delta)}`);
        }
        if (delta.next_review_changed) {
          parts.push("next changed");
        }
        parts.push(delta.queue_fingerprint_changed ? "fingerprint changed" : "fingerprint same");
        return parts.join(" / ");
      };
    },
    faceModelConfusionReportExportItems() {
      return Array.isArray(this.faceModelConfusionReportExports) ? this.faceModelConfusionReportExports.slice(0, 3) : [];
    },
    faceModelConfusionReportExportSummary() {
      if (this.faceModelConfusionReportExportsError) {
        return this.faceModelConfusionReportExportsError;
      }
      const count = this.faceModelConfusionReportExportItems.length;
      if (!count) {
        return this.confusionReportExportsBusy ? "Loading review packs" : "";
      }
      return `Review packs ${this.formatNumber(count)}`;
    },
    faceModelConfusionReportExportLine() {
      return (item) => {
        const target = item?.target_requested ? (item.target_name || `#${item.target_cluster_id || "-"}`) : "all risks";
        return `${target} / risks ${this.formatNumber(item?.risk_count || 0)} / high ${this.formatNumber(item?.high_count || 0)}`;
      };
    },
    faceModelConfusionReportExportDeltaLine() {
      return (item) => {
        const delta = item?.previous_delta || null;
        if (!delta?.previous_name) {
          return "";
        }
        const parts = [];
        if (delta.risk_count_delta !== null && delta.risk_count_delta !== undefined) {
          parts.push(`risks ${this.formatSignedNumber(delta.risk_count_delta)}`);
        }
        if (delta.high_count_delta !== null && delta.high_count_delta !== undefined) {
          parts.push(`high ${this.formatSignedNumber(delta.high_count_delta)}`);
        }
        if (delta.target_changed) {
          parts.push("target changed");
        }
        if (delta.model_version_changed) {
          parts.push("model changed");
        }
        return parts.join(" / ");
      };
    },
    faceModelConfusionDecisionExportItems() {
      return Array.isArray(this.faceModelConfusionDecisionExports) ? this.faceModelConfusionDecisionExports.slice(0, 3) : [];
    },
    faceModelConfusionDecisionExportSummary() {
      if (this.faceModelConfusionDecisionExportsError) {
        return this.faceModelConfusionDecisionExportsError;
      }
      const count = this.faceModelConfusionDecisionExportItems.length;
      if (!count) {
        return this.confusionDecisionExportsBusy ? "Loading decision files" : "";
      }
      return `Decision files ${this.formatNumber(count)}`;
    },
    faceModelConfusionDecisionApplyCandidateLine() {
      const candidate = this.faceModelConfusionDecisionApplyCandidate;
      if (!candidate) {
        return "";
      }
      const parts = [
        `Next apply candidate: ${candidate.name || candidate.json_name || "decision file"}`,
        `${this.formatNumber(candidate.applyable_count || 0)} applyable`,
        `${this.formatNumber(candidate.effective_change_count || 0)} change(s)`,
      ];
      if (candidate.target_pair_count) {
        parts.push(`target ${this.formatNumber(candidate.applyable_target_pair_count || 0)}/${this.formatNumber(candidate.target_pair_count || 0)}`);
      }
      if (candidate.requires_confirmation) {
        parts.push("confirm-reviewed required");
      }
      return parts.join(" / ");
    },
    faceModelConfusionDecisionApplyPreviewLine() {
      if (this.faceModelConfusionDecisionApplyError) {
        return this.faceModelConfusionDecisionApplyError;
      }
      const preview = this.faceModelConfusionDecisionApplyPreview;
      if (!preview) {
        return "";
      }
      const impact = preview.apply_impact || {};
      const source = preview.source_pack_integrity || {};
      const parts = [
        `Dry run ${preview.ok ? "OK" : "needs review"}`,
        `${this.formatNumber(preview.applyable_count || 0)}/${this.formatNumber(preview.total_rows || 0)} applyable`,
        `+${this.formatNumber(impact.would_create_count || 0)} create`,
        `${this.formatNumber(impact.would_update_count || 0)} update`,
      ];
      if (source.status) {
        parts.push(`source ${source.ok ? source.status : "blocked"}`);
      }
      if (preview.requires_confirmation || preview.review_confirmation?.required_before_apply) {
        parts.push("manual confirmation required");
      }
      return parts.join(" / ");
    },
    faceModelConfusionDecisionExportLine() {
      return (item) => {
        const impact = item?.apply_impact || {};
        const blockers = Array.isArray(item?.blockers) ? item.blockers : [];
        const state = item?.apply_blocked
          ? `blocked: ${(blockers.length ? blockers : ["preview"]).join(", ")}`
          : item?.requires_confirmation
            ? "needs human confirmation"
            : item?.preview_ok
              ? "dry-run OK"
              : "needs review";
        return `${state} / applyable ${this.formatNumber(item?.applyable_count || 0)}/${this.formatNumber(item?.total_rows || 0)} / impact +${this.formatNumber(impact.would_create_count || 0)} create, ${this.formatNumber(impact.would_update_count || 0)} update`;
      };
    },
    faceModelConfusionDecisionExportDetailLine() {
      return (item) => {
        const parts = [];
        const source = item?.source_pack_integrity || {};
        if (source.status) {
          parts.push(`source ${source.ok ? source.status : "blocked"}`);
        }
        const coverage = item?.target_coverage || {};
        if (coverage.target_pair_count) {
          parts.push(`target ${this.formatNumber(coverage.applyable_target_pair_count || 0)}/${this.formatNumber(coverage.target_pair_count || 0)}`);
        }
        const confirmation = item?.review_confirmation || {};
        if (confirmation.prefilled_count) {
          parts.push(`prefilled ${this.formatNumber(confirmation.prefilled_count)}`);
        }
        if (item?.error) {
          parts.push(String(item.error).slice(0, 120));
        }
        return parts.join(" / ");
      };
    },
    faceModelRepairQueuePrimaryActionLine() {
      const action = this.faceModelRepairQueue?.primary_action;
      if (!action) return "";
      const parts = [];
      if (action.action_label) {
        parts.push(`下一步 ${action.action_label}`);
      }
      if (action.canonical) {
        parts.push(`目标 ${action.canonical}`);
      } else if (action.pair_label) {
        parts.push(action.pair_label);
      }
      if (action.will_write_database) {
        parts.push(action.will_create_backup ? "写库前会备份" : "会写本地库");
      } else {
        parts.push("只读");
      }
      if (action.original_media_untouched) {
        parts.push("不碰原始媒体");
      }
      return parts.join(" · ");
    },
    faceModelRepairQueuePrimarySafetyLine() {
      const safety = this.faceModelRepairQueue?.primary_action?.safety_summary || {};
      if (!safety.write_summary && !safety.next_required) return "";
      const parts = [];
      if (safety.write_summary) {
        parts.push(safety.write_summary);
      }
      if (safety.requires_human_confirmation) {
        parts.push("需要人工确认");
      }
      if (safety.requires_database_backup) {
        parts.push(`备份 ${safety.backup_scope || "SQLite app.db"}`);
      }
      if (safety.next_required) {
        parts.push(`后续 ${safety.next_required}`);
      }
      return parts.join(" · ");
    },
    faceModelRepairQueuePrimaryAliasGroup() {
      const action = this.faceModelRepairQueue?.primary_action || {};
      const groups = this.faceModelRepairQueueAliasGroups;
      if (!groups.length) return null;
      const targetId = Number(action.target_cluster_id || 0);
      const canonical = String(action.canonical || "").toLowerCase();
      return groups.find((group) => {
        if (targetId && Number(group.target_cluster_id || 0) === targetId) return true;
        return canonical && String(group.canonical || "").toLowerCase() === canonical;
      }) || groups[0];
    },
    faceModelRepairQueuePrimaryRunLabel() {
      const code = this.faceModelRepairQueue?.primary_action?.action_code || "";
      if (code === "validate_confusion_reviews") {
        return "Validate reviews";
      }
      const labels = {
        mark_same_person: "标记同组",
        merge_group: "合并整组",
        preview_merge: "预检合并",
        review_alias_group: "打开复核",
        review_confusion_pair: "打开复核",
        review_confusions: "打开复核",
      };
      return labels[code] || "执行下一步";
    },
    faceModelRepairQueuePrimaryRunDisabled() {
      const action = this.faceModelRepairQueue?.primary_action || {};
      const code = action.action_code || "";
      if (!code || this.repairQueuePrimaryActionBusy) return true;
      const group = this.faceModelRepairQueuePrimaryAliasGroup;
      if (["mark_same_person", "merge_group", "preview_merge", "review_alias_group"].includes(code) && !group) return true;
      if (code === "mark_same_person") return this.faceModelAliasGroupActionDisabled(group);
      if (code === "merge_group") return this.faceModelAliasGroupMergeDisabled(group);
      if (code === "preview_merge") return !group;
      return false;
    },
    faceModelRepairQueuePrimaryFingerprint() {
      return this.faceModelRepairQueue?.primary_action?.queue_fingerprint || "";
    },
    faceModelRepairQueueItems() {
      const items = this.faceModelRepairQueue?.steps;
      return Array.isArray(items) ? items.slice(0, 4) : [];
    },
    faceModelRepairQueueAliasGroups() {
      const groups = this.faceModelRepairQueue?.alias_groups;
      return Array.isArray(groups) ? groups.slice(0, 3) : [];
    },
    faceModelRepairQueueAliasGroupSummary() {
      const groups = this.faceModelRepairQueueAliasGroups;
      if (!groups.length) return "";
      const pending = groups.reduce((total, group) => total + Number(group.pending_pair_count || 0), 0);
      return `待复核别名组 ${this.formatNumber(groups.length)} · pair ${this.formatNumber(pending)}`;
    },
    faceModelRepairQueueAliasGroupPairLine() {
      return (group) => {
        const pairs = Array.isArray(group?.pending_pairs) ? group.pending_pairs : [];
        const plan = group?.merge_plan || {};
        const planParts = [];
        if (plan.next_action_label) {
          planParts.push(`下一步 ${plan.next_action_label}`);
        }
        if (plan.source_count) {
          planParts.push(`待合并 ${this.formatNumber(plan.source_count)}`);
        }
        if (plan.moved_face_count_estimate) {
          planParts.push(`预计 ${this.formatNumber(plan.moved_face_count_estimate)} 人脸`);
        }
        const planLine = planParts.join(" · ");
        if (!pairs.length) {
          return planLine ? `别名关系已无待处理 pair · ${planLine}` : "别名关系已无待处理 pair";
        }
        const pairLine = pairs.slice(0, 2).map((pair) => {
          const left = pair.left_name || `#${pair.left_cluster_id || "-"}`;
          const right = pair.right_name || `#${pair.right_cluster_id || "-"}`;
          const source = pair.source === "report" ? "报告" : "相似";
          const risk = pair.risk || "risk";
          return `${left} ↔ ${right} · ${source} ${risk}`;
        }).join("；");
        return planLine ? `${pairLine} · ${planLine}` : pairLine;
      };
    },
    faceModelRepairQueueAliasGroupEvidenceLine() {
      return (group) => {
        const evidence = group?.review_evidence || {};
        const parts = [];
        if (evidence.label) {
          parts.push(`${evidence.label} ${this.formatNumber(evidence.score || 0)} 分`);
        }
        const reasons = Array.isArray(evidence.reasons) ? evidence.reasons.filter(Boolean) : [];
        if (reasons.length) {
          parts.push(reasons.slice(0, 3).join("；"));
        }
        if (evidence.human_confirmation_required) {
          parts.push("需人工确认");
        }
        if (evidence.automatic_merge_allowed === false) {
          parts.push("不自动合并");
        }
        return parts.join(" · ");
      };
    },
    faceModelRepairQueueAliasGroupSafetyLine() {
      return (group) => {
        const safety = group?.merge_plan?.safety_summary || {};
        if (!safety.write_summary && !safety.next_required) return "";
        const parts = [];
        if (safety.write_summary) {
          parts.push(safety.write_summary);
        }
        if (safety.requires_human_confirmation) {
          parts.push("需要人工确认");
        }
        if (safety.requires_database_backup) {
          parts.push(`备份 ${safety.backup_scope || "SQLite app.db"}`);
        }
        return parts.join(" · ");
      };
    },
    faceModelRepairQueueAliasGroupCovers() {
      return (group) => {
        const members = Array.isArray(group?.members) ? group.members : [];
        return members
          .filter((member) => member?.cover_url)
          .slice(0, 4)
          .map((member) => ({
            url: member.cover_url,
            name: member.name || `#${member.cluster_id || ""}`,
          }));
      };
    },
    faceModelRepairQueueStateLabel() {
      return (item) => ({
        current: "当前",
        blocked: "等待前置",
        queued: "排队",
        done: "完成",
      }[item?.state] || item?.state || "待处理");
    },
    faceModelRepairQueueActionLabel() {
      return (item) => item?.action_label || this.faceModelRepairPlanActionLabel(item);
    },
    faceModelQualityGateMetricLines() {
      const evaluation = this.faceModelQualityPlan?.quality_gate?.evaluation || {};
      if (!evaluation.report) {
        return [];
      }
      const lines = [];
      if (evaluation.evaluated !== null && evaluation.evaluated !== undefined) {
        lines.push(`样本 ${this.formatNumber(evaluation.evaluated)} · 准确 ${this.formatPercent(evaluation.accuracy)} · unknown ${this.formatPercent(evaluation.unknown_rate)} · 误识别 ${this.formatPercent(evaluation.misidentify_rate)}`);
      }
      if (evaluation.message) {
        lines.push(evaluation.message);
      }
      return lines;
    },
    faceModelQualityPlanReviewLine() {
      const review = this.faceModelQualityPlan?.confusion_review || {};
      const remaining = Number(review.remaining || 0);
      const reviewed = Number(review.reviewed_total || 0);
      const source = Math.max(Number(review.source_count || 0), remaining + reviewed);
      if (!source && !remaining) {
        return "";
      }
      const high = Number(review.high_remaining || 0);
      const same = Number(review.reviewed_same_person || 0);
      const alias = Number(review.possible_label_alias || 0);
      const labelIssue = Number(review.label_quality_issue || 0);
      const confirmedWrong = Number(review.reviewed_report_misidentification || 0);
      const parts = [
        `复核进度 ${this.formatNumber(reviewed)} / ${this.formatNumber(source)}`,
        `待处理 ${this.formatNumber(remaining)}`,
        `高风险 ${this.formatNumber(high)}`,
      ];
      if (alias) parts.push(`标签别名 ${this.formatNumber(alias)}`);
      if (labelIssue) parts.push(`标签提示 ${this.formatNumber(labelIssue)}`);
      if (confirmedWrong) parts.push(`已确认误识别 ${this.formatNumber(confirmedWrong)}`);
      if (same) parts.push(`同一人待合并 ${this.formatNumber(same)}`);
      return parts.join(" · ");
    },
    faceModelConfusionToolbarLabel() {
      const review = this.faceModelQualityPlan?.confusion_review || {};
      const summary = this.faceModelConfusions?.summary || {};
      const remaining = Number(review.remaining ?? summary.count ?? 0);
      return remaining > 0 ? `复核混淆 ${this.formatNumber(remaining)}` : "复核混淆";
    },
    faceModelQualityPlanReviewNextLine() {
      const item = this.faceModelQualityPlan?.confusion_review?.next_item;
      if (!item) {
        return "";
      }
      const left = item.left?.name || `#${item.left?.cluster_id || "-"}`;
      const right = item.right?.name || `#${item.right?.cluster_id || "-"}`;
      const suggestion = item.suggestion?.label || item.risk || "复核";
      const priority = item.review_priority?.label || "";
      const actionLabels = {
        merge_or_mark_same_person: "优先确认是否同一人",
        mark_distinct_or_merge: "判断不同人或合并",
        manual_review: "人工复核",
      };
      const action = actionLabels[item.recommended_action] || "人工复核";
      return `下一组 ${left} ↔ ${right} · ${priority || suggestion} · ${action}`;
    },
    faceModelQualityPlanReviewNextContextLine() {
      const group = this.faceModelQualityPlan?.confusion_review?.next_item?.review_context?.alias_group;
      if (!group) {
        return "";
      }
      const parts = [
        `别名组 ${group.canonical || "-"}`,
        `成员 ${this.formatNumber(group.member_count || 0)}`,
        `待处理 ${this.formatNumber(group.pending_pair_count || 0)}`,
      ];
      if (group.same_person_pair_count) {
        parts.push(`已同组 ${this.formatNumber(group.same_person_pair_count)}`);
      }
      if (group.distinct_pair_count) {
        parts.push(`已排除 ${this.formatNumber(group.distinct_pair_count)}`);
      }
      if (group.misidentified_count) {
        parts.push(`误识别 ${this.formatNumber(group.misidentified_count)}`);
      }
      return parts.join(" · ");
    },
    faceModelQualityPlanAliasGroups() {
      const groups = this.faceModelQualityPlan?.label_hygiene?.alias_groups;
      return Array.isArray(groups) ? groups.slice(0, 4) : [];
    },
    faceModelQualityPlanAliasGroupSummary() {
      const hygiene = this.faceModelQualityPlan?.label_hygiene || {};
      const count = Number(hygiene.group_count || 0);
      const members = Number(hygiene.member_count || 0);
      if (!count) return "";
      return `标签别名组 ${this.formatNumber(count)} · 涉及人物 ${this.formatNumber(members)}`;
    },
    faceModelAliasGroupMembers() {
      return (group) => {
        const members = Array.isArray(group?.members) ? group.members : [];
        return members.map((member) => member.name || `#${member.cluster_id}`).join(" / ");
      };
    },
    faceModelAliasGroupEvidence() {
      return (group) => {
        const parts = [
          `pair ${this.formatNumber(group?.pair_count || 0)}`,
          `报告 ${this.formatNumber(group?.report_pair_count || 0)}`,
        ];
        if (group?.pending_pair_count !== null && group?.pending_pair_count !== undefined) parts.push(`待处理 ${this.formatNumber(group.pending_pair_count)}`);
        if (group?.same_person_pair_count) parts.push(`已同组 ${this.formatNumber(group.same_person_pair_count)}`);
        if (group?.distinct_pair_count) parts.push(`已排除 ${this.formatNumber(group.distinct_pair_count)}`);
        if (group?.misidentified_count) parts.push(`误识别 ${this.formatNumber(group.misidentified_count)}`);
        if (group?.max_similarity !== null && group?.max_similarity !== undefined) parts.push(`最高相似 ${this.formatPercent(group.max_similarity)}`);
        const plan = this.faceModelAliasGroupMergePlan(group);
        if (plan.targetName) parts.push(`目标 ${plan.targetName}`);
        if (plan.sourceCount) parts.push(`待合并 ${this.formatNumber(plan.sourceCount)}`);
        return parts.join(" · ");
      };
    },
    faceModelAliasGroupMergePlan() {
      return (group) => {
        const members = (Array.isArray(group?.members) ? group.members : [])
          .map((member) => ({
            clusterId: Number(member.cluster_id),
            name: member.name || `人物 ${member.cluster_id}`,
            canonical: member.canonical || "",
            faceCount: Number(member.face_count || 0),
          }))
          .filter((member) => Number.isFinite(member.clusterId));
        if (!members.length) {
          return { target: null, sources: [], targetName: "", sourceNames: [], sourceIds: [], sourceCount: 0, movedFaceCount: 0 };
        }
        const canonical = String(group?.canonical || "").trim();
        const exactCanonical = members.find((member) => canonical && member.name === canonical);
        const target = exactCanonical || members.slice().sort((left, right) => (right.faceCount - left.faceCount) || left.name.localeCompare(right.name))[0];
        const sources = members.filter((member) => member.clusterId !== target.clusterId);
        return {
          target,
          sources,
          targetName: target.name,
          sourceNames: sources.map((member) => member.name),
          sourceIds: sources.map((member) => member.clusterId),
          sourceCount: sources.length,
          movedFaceCount: sources.reduce((total, member) => total + member.faceCount, 0),
        };
      };
    },
    faceModelAliasGroupStateClass() {
      return (group) => {
        if (group?.has_distinct_review || Number(group?.distinct_pair_count || 0) > 0) return "blocked";
        if (group?.all_pairs_marked_same_person || Number(group?.pending_pair_count || 0) === 0) return "current";
        return "available";
      };
    },
    faceModelAliasGroupActionLabel() {
      return (group) => {
        if (group?.has_distinct_review || Number(group?.distinct_pair_count || 0) > 0) return "已排除";
        if (group?.all_pairs_marked_same_person || Number(group?.pending_pair_count || 0) === 0) return "已标记";
        return "标记同组";
      };
    },
    faceModelAliasGroupActionDisabled() {
      return (group) => {
        if (this.aliasGroupReviewBusy) return true;
        if (group?.has_distinct_review || Number(group?.distinct_pair_count || 0) > 0) return true;
        if (group?.all_pairs_marked_same_person) return true;
        return this.aliasGroupReviewPairs(group).length === 0;
      };
    },
    faceModelAliasGroupMergeLabel() {
      return (group) => {
        if (group?.has_distinct_review || Number(group?.distinct_pair_count || 0) > 0) return "不可合并";
        if (!group?.all_pairs_marked_same_person) return "先标记";
        const plan = this.faceModelAliasGroupMergePlan(group);
        return plan.sourceCount ? "合并整组" : "无需合并";
      };
    },
    faceModelAliasGroupMergeDisabled() {
      return (group) => {
        if (this.aliasGroupMergeBusy) return true;
        if (group?.has_distinct_review || Number(group?.distinct_pair_count || 0) > 0) return true;
        if (!group?.all_pairs_marked_same_person) return true;
        const plan = this.faceModelAliasGroupMergePlan(group);
        return !plan.sourceIds.length || !plan.target?.clusterId;
      };
    },
    faceModelQualityPlanActions() {
      const actions = Array.isArray(this.faceModelQualityPlan?.next_actions) ? this.faceModelQualityPlan.next_actions : [];
      return actions.slice(0, 3);
    },
    faceModelQualityPlanActionLabel() {
      return (item) => {
        const priority = item?.priority ? `${item.priority} · ` : "";
        return `${priority}${item?.label || item?.code || "action"}`;
      };
    },
    faceModelQualityPlanActionStateText() {
      return (item) => {
        const labels = {
          current: "当前",
          todo: "待办",
          blocked: "阻断",
          done: "完成",
        };
        return labels[item?.state] || item?.state || "计划";
      };
    },
    faceModelQualityPlanConfusionLines() {
      const items = Array.isArray(this.faceModelQualityPlan?.top_confusions) ? this.faceModelQualityPlan.top_confusions : [];
      return items.slice(0, 3).map((item) => {
        const left = item.left?.name || `#${item.left?.cluster_id || "-"}`;
        const right = item.right?.name || `#${item.right?.cluster_id || "-"}`;
        const suggestion = item.suggestion?.label || item.risk || "review";
        const similarity = item.similarity === null || item.similarity === undefined ? "" : ` · ${this.formatPercent(item.similarity)}`;
        return `${left} -> ${right} · ${suggestion}${similarity}`;
      });
    },
    faceModelQualityPlanCommands() {
      const commands = Array.isArray(this.faceModelQualityPlan?.recommended_commands) ? this.faceModelQualityPlan.recommended_commands : [];
      return commands.slice(0, 5);
    },
    faceModelQualityPlanExportItems() {
      return Array.isArray(this.faceModelQualityPlanExports) ? this.faceModelQualityPlanExports.slice(0, 4) : [];
    },
    faceModelQualityPlanExportSummary() {
      if (this.faceModelQualityPlanExportsError) {
        return this.faceModelQualityPlanExportsError;
      }
      const count = this.faceModelQualityPlanExportItems.length;
      if (!count) {
        return this.qualityPlanExportsBusy ? "正在读取质量计划快照" : "";
      }
      return `最近质量计划快照 ${this.formatNumber(count)} 条`;
    },
    faceModelQualityPlanExportLine() {
      return (item) => {
        const parts = [
          this.shortModelVersion(item?.model_version || ""),
          `评估 ${item?.evaluation_gate || "-"}`,
          `混淆 ${this.formatNumber(item?.remaining_confusions || 0)}`,
          `证据 ${this.formatNumber(item?.evidence_file_count || 0)}`,
        ];
        if (item?.missing_evidence_file_count) {
          parts.push(`缺失 ${this.formatNumber(item.missing_evidence_file_count)}`);
        }
        return parts.filter(Boolean).join(" · ");
      };
    },
    faceModelQualityPlanExportDeltaLine() {
      return (item) => {
        const delta = item?.previous_delta || null;
        if (!delta?.previous_name) {
          return "";
        }
        const parts = [];
        if (delta.remaining_confusions_delta !== null && delta.remaining_confusions_delta !== undefined) {
          parts.push(`Δ混淆 ${this.formatSignedNumber(delta.remaining_confusions_delta)}`);
        }
        if (delta.high_confusions_delta !== null && delta.high_confusions_delta !== undefined) {
          parts.push(`高风险 ${this.formatSignedNumber(delta.high_confusions_delta)}`);
        }
        parts.push(delta.face_index_changed ? "索引变更" : "索引未变");
        parts.push(delta.evaluation_report_changed ? "评估变更" : "评估未变");
        return parts.join(" · ");
      };
    },
    faceModelQualityPlanStrictHoldoutLine() {
      const strict = this.faceModelQualityPlan?.strict_holdout || {};
      if (!strict.required) {
        return "";
      }
      const root = strict.recommended_training_root || "-";
      const manifest = strict.holdout_manifest || "-";
      return `需要 strict holdout · ${root} · ${manifest}`;
    },
    faceModelQualityPlanStrictCandidates() {
      const summary = this.faceModelQualityPlan?.strict_holdout?.strict_candidates || {};
      const items = Array.isArray(summary.items) ? summary.items : [];
      return items.slice(0, 4);
    },
    faceModelQualityPlanStrictCandidateSummary() {
      const summary = this.faceModelQualityPlan?.strict_holdout?.strict_candidates || {};
      const count = Number(summary.count || 0);
      if (!count) {
        return "";
      }
      const blocked = this.faceModelQualityPlanStrictCandidates.filter((item) => item.evidence_blocking).length;
      const candidate = this.faceModelQualityPlanStrictCandidates.find((item) => item.source === "candidate_index");
      const parts = [`严格候选 ${this.formatNumber(count)} 个`];
      if (candidate) {
        parts.push(`最新候选 ${this.shortModelVersion(candidate.model_version)}`);
      }
      if (blocked) {
        parts.push(`${this.formatNumber(blocked)} 个不建议使用`);
      }
      return parts.join(" · ");
    },
    faceModelQualityPlanStrictCandidateSourceLabel() {
      return (item) => {
        const source = item?.source || "";
        if (source === "candidate_index") return "候选未安装";
        if (source === "installed_version") return "历史版本";
        if (source === "current_index") return "当前模型";
        return source || "未知来源";
      };
    },
    faceModelQualityPlanStrictCandidateStateClass() {
      return (item) => {
        if (item?.is_current) return "current";
        if (item?.evidence_blocking || item?.comparison_verdict === "candidate_worse") return "blocked";
        if (item?.restore_available) return "available";
        return "stale";
      };
    },
    faceModelQualityPlanStrictCandidateStateText() {
      return (item) => {
        if (item?.is_current) return "当前";
        if (item?.evidence_blocking || item?.comparison_verdict === "candidate_worse") return "不建议";
        if (item?.restore_available) return "可恢复";
        return "仅作证据";
      };
    },
    faceModelQualityPlanStrictCandidateMetrics() {
      return (item) => {
        const parts = [];
        if (item?.quality_gate) parts.push(`门禁 ${item.quality_gate}`);
        if (item?.accuracy !== null && item?.accuracy !== undefined) parts.push(`准确 ${this.formatPercent(item.accuracy)}`);
        if (item?.unknown_rate !== null && item?.unknown_rate !== undefined) parts.push(`unknown ${this.formatPercent(item.unknown_rate)}`);
        if (item?.misidentify_rate !== null && item?.misidentify_rate !== undefined) parts.push(`误识别 ${this.formatPercent(item.misidentify_rate)}`);
        if (item?.comparison_verdict) parts.push(this.evaluationVerdictText(item.comparison_verdict));
        return parts.join(" · ");
      };
    },
    faceModelConfusionAliasGroups() {
      const groups = this.faceModelConfusions?.label_hygiene_groups;
      return Array.isArray(groups) ? groups.slice(0, 5) : [];
    },
    faceModelConfusionAliasGroupSummary() {
      const groups = this.faceModelConfusionAliasGroups;
      if (!groups.length) return "";
      const members = groups.reduce((total, group) => total + Number(group.member_count || 0), 0);
      return `标签别名组 ${this.formatNumber(groups.length)} · 涉及人物 ${this.formatNumber(members)}`;
    },
    faceModelConfusionSummary() {
      if (!this.faceModel?.exists) {
        return "未生成索引";
      }
      const summary = this.faceModelConfusions?.summary || {};
      const count = Number(summary.count || 0);
      if (!count) {
        return "暂无高风险混淆";
      }
      const high = Number(summary.high || 0);
      const medium = Number(summary.medium || 0);
      const report = Number(summary.report_count || 0);
      const alias = Number(summary.possible_label_alias || 0);
      const likelySame = Number(summary.likely_same_person || 0);
      const confirmedWrong = Number(summary.reviewed_report_misidentification || 0);
      const reportText = report ? ` · 报告 ${this.formatNumber(report)}` : "";
      const aliasText = alias ? ` · 标签别名 ${this.formatNumber(alias)}` : "";
      const likelyText = likelySame ? ` · 疑似重复 ${this.formatNumber(likelySame)}` : "";
      const confirmedWrongText = confirmedWrong ? ` · 已确认误识别 ${this.formatNumber(confirmedWrong)}` : "";
      return `${this.formatNumber(count)} 组风险 · 高 ${this.formatNumber(high)} · 中 ${this.formatNumber(medium)}${reportText}${aliasText}${likelyText}${confirmedWrongText}`;
    },
    faceModelConfusionItems() {
      return this.faceModelConfusions?.items || [];
    },
    faceModelConfusionFilteredItems() {
      const statusFilter = this.faceModelConfusionFilter || "unreviewed";
      const suggestionFilter = this.faceModelConfusionSuggestionFilter || "all";
      return this.faceModelConfusionItems.filter((item) => {
        const decision = this.faceModelConfusionReviewDecision(item);
        const reviewed = Boolean(decision);
        if (statusFilter === "unreviewed" && reviewed) return false;
        if (statusFilter === "reviewed" && !reviewed) return false;
        if (statusFilter === "distinct" && decision !== "distinct") return false;
        if (statusFilter === "same_person" && decision !== "same_person") return false;
        if (suggestionFilter !== "all" && item?.suggestion?.code !== suggestionFilter) return false;
        return true;
      });
    },
    faceModelConfusionReviewSummary() {
      const items = this.faceModelConfusionItems;
      const total = items.length;
      const reviewed = items.filter((item) => this.hasFaceModelConfusionReview(item)).length;
      const distinct = items.filter((item) => this.isFaceModelConfusionReviewed(item)).length;
      const samePerson = items.filter((item) => this.isFaceModelConfusionSamePerson(item)).length;
      const remaining = Math.max(0, total - reviewed);
      const visible = this.faceModelConfusionFilteredItems.length;
      const summary = this.faceModelConfusions?.summary || {};
      const alias = Number(summary.possible_label_alias || 0);
      const labelIssue = Number(summary.label_quality_issue || 0);
      const likelySame = Number(summary.likely_same_person || 0);
      const markedSame = Number(summary.reviewed_same_person || 0);
      const report = Number(summary.reported_misidentification || summary.report_count || 0);
      const confirmedWrong = Number(summary.reviewed_report_misidentification || 0);
      const parts = [
        `未处理 ${this.formatNumber(remaining)} / ${this.formatNumber(total)}`,
        `已处理 ${this.formatNumber(reviewed)}`,
        `当前显示 ${this.formatNumber(visible)}`,
      ];
      if (distinct) parts.push(`不同人 ${this.formatNumber(distinct)}`);
      if (samePerson) parts.push(`同一人 ${this.formatNumber(samePerson)}`);
      if (alias) parts.push(`标签别名 ${this.formatNumber(alias)}`);
      if (labelIssue) parts.push(`标签提示 ${this.formatNumber(labelIssue)}`);
      if (likelySame) parts.push(`疑似重复 ${this.formatNumber(likelySame)}`);
      if (markedSame) parts.push(`已标记同一人 ${this.formatNumber(markedSame)}`);
      if (report) parts.push(`评估误识别 ${this.formatNumber(report)}`);
      if (confirmedWrong) parts.push(`已确认误识别 ${this.formatNumber(confirmedWrong)}`);
      return parts.join(" · ");
    },
    faceModelConfusionSuggestionOptions() {
      const summary = this.faceModelConfusions?.summary || {};
      const counts = summary.suggestion_counts || {};
      const option = (label, value) => {
        const count = value === "all" ? this.faceModelConfusionItems.length : Number(counts[value] || 0);
        return { label: `${label}${count ? " " + this.formatNumber(count) : ""}`, value };
      };
      return [
        option("全部建议", "all"),
        option("标签别名", "possible_label_alias"),
        option("疑似重复", "likely_same_person"),
        option("评估误识别", "reported_misidentification"),
        option("高相似", "strong_similarity"),
        option("人工复核", "manual_review"),
      ];
    },
    faceModelConfusionStateClass() {
      const summary = this.faceModelConfusions?.summary || {};
      if (Number(summary.high || 0) > 0) return "stale";
      if (Number(summary.count || 0) > 0) return "missing";
      return "current";
    },
    faceModelConfusionStateText() {
      const summary = this.faceModelConfusions?.summary || {};
      if (Number(summary.high || 0) > 0) return "高风险";
      if (Number(summary.count || 0) > 0) return "待复核";
      return "正常";
    },
    faceModelConfusionLines() {
      const items = this.faceModelConfusions?.items || [];
      return items.slice(0, 3).map((item) => {
        const left = item.left?.name || `#${item.left?.cluster_id}`;
        const right = item.right?.name || `#${item.right?.cluster_id}`;
        const source = item.source === "report" ? "报告" : "相似度";
        const metric = item.source === "report" ? `${item.reason || "误识别风险"}` : `${this.formatPercent(item.similarity)}`;
        return `${left} ↔ ${right} · ${source} ${metric}`;
      });
    },
    faceModelConfusionTitle() {
      return this.faceModelConfusionLines.join("\n");
    },
    faceModelReviewWorkflowState() {
      if (!this.faceModel?.exists) {
        return "missing";
      }
      if (this.faceModelBusy) {
        return "exporting";
      }
      if (this.evaluationBusy) {
        return "evaluating";
      }
      if (this.faceModel?.needs_update || this.faceModelReviewDirty) {
        return "needs_export";
      }
      if (!this.latestEvaluationReport || this.latestEvaluationReport?.index_model_version !== this.faceModel?.model_version) {
        return "needs_evaluation";
      }
      const gate = this.latestEvaluationReport?.quality_gate?.status || "";
      if (gate === "unsafe" || gate === "needs_review") {
        return "reviewing";
      }
      return "current";
    },
    faceModelReviewWorkflowText() {
      const labels = {
        missing: "先生成索引",
        exporting: "正在更新索引",
        evaluating: "正在评估",
        needs_export: "待更新索引",
        needs_evaluation: "待重新评估",
        reviewing: "继续复核",
        current: "流程已同步",
      };
      return labels[this.faceModelReviewWorkflowState] || "待处理";
    },
    faceModelReviewWorkflowHint() {
      if (this.faceModelReviewWorkflowState === "needs_export") {
        return this.faceModelReviewLastAction || "人物标签已调整，先更新私人特征索引，再重新跑 holdout 评估。";
      }
      if (this.faceModelReviewWorkflowState === "needs_evaluation") {
        return "索引已可用，下一步生成评估报告，确认误识别率是否下降。";
      }
      if (this.faceModelReviewWorkflowState === "reviewing") {
        return "评估仍提示风险，优先处理高风险混淆对。";
      }
      if (this.faceModelReviewWorkflowState === "current") {
        return "当前索引和最近评估已对齐。";
      }
      return "按顺序处理混淆、更新索引、重新评估。";
    },
    faceModelReviewStepClasses() {
      const state = this.faceModelReviewWorkflowState;
      return {
        review: state === "reviewing" ? "active" : (state === "current" ? "done" : "active"),
        export: state === "needs_export" || state === "exporting" ? "active" : (state === "needs_evaluation" || state === "evaluating" || state === "current" ? "done" : ""),
        evaluate: state === "needs_evaluation" || state === "evaluating" ? "active" : (state === "current" ? "done" : ""),
      };
    },
    firstFaceModelConfusionClusterId() {
      const first = this.faceModelConfusions?.items?.[0];
      return first?.left?.cluster_id || null;
    },
    trainingRunStateClass() {
      const status = this.latestTrainingRun?.status || "missing";
      if (status === "completed") return "current";
      if (status === "running" || status === "paused" || status === "pending") return "stale";
      return "missing";
    },
    trainingRunStateText() {
      const labels = {
        pending: "等待中",
        running: "训练中",
        paused: "已暂停",
        completed: "已完成",
        failed: "失败",
        cancelled: "已取消",
      };
      return labels[this.latestTrainingRun?.status] || "暂无训练";
    },
    trainingRunSummary() {
      if (!this.latestTrainingRun) {
        return "尚未创建状态化训练任务";
      }
      const completed = this.formatNumber(this.latestTrainingRun.completed_files || 0);
      const total = this.formatNumber(this.latestTrainingRun.total_files || 0);
      const selected = this.formatNumber(this.latestTrainingRun.selected_faces || 0);
      const rejected = this.formatNumber(this.latestTrainingRun.rejected_faces || 0);
      return `${completed} / ${total} 文件 · 采用 ${selected} · 排除 ${rejected}`;
    },
    trainingProgressDetailLine() {
      if (!this.latestTrainingRun) {
        return "";
      }
      const progress = this.latestTrainingProgress || {};
      const remaining = Number(progress.remaining_files ?? Math.max(0, Number(this.latestTrainingRun.total_files || 0) - Number(this.latestTrainingRun.completed_files || 0)));
      const percent = Number(progress.percent ?? this.trainingProgressPercent);
      const speed = Number(progress.files_per_second || 0);
      const eta = progress.eta_seconds;
      const pieces = [
        `剩余 ${this.formatNumber(remaining)} 文件`,
        `${Number.isFinite(percent) ? percent.toFixed(percent >= 10 ? 0 : 1) : 0}%`,
      ];
      if (speed > 0) {
        pieces.push(`${speed.toFixed(speed >= 10 ? 1 : 2)} 文件/秒`);
      }
      if (eta !== null && eta !== undefined) {
        pieces.push(`ETA ${this.formatEta(Number(eta))}`);
      }
      return `进度 · ${pieces.join(" · ")}`;
    },
    trainingSampleDetailLines() {
      const summary = this.latestTrainingSampleSummary;
      if (!summary) {
        return [];
      }
      const faceDecisions = summary.face_decisions || {};
      const fileDecisions = summary.file_decisions || {};
      const lines = [];
      const selected = Number(faceDecisions.selected || 0);
      const rejected = Number(faceDecisions.rejected || 0);
      if (selected || rejected) {
        lines.push(`人脸样本 采用 ${this.formatNumber(selected)} · 排除 ${this.formatNumber(rejected)}`);
      }
      const noFaceRows = (summary.reasons || [])
        .filter((item) => item.reason === "no_faces")
        .reduce((total, item) => total + Number(item.file_rows || item.rows || 0), 0);
      if (noFaceRows) {
        lines.push(`无脸文件 ${this.formatNumber(noFaceRows)} · 不计入排除人脸`);
      } else if (Number(fileDecisions.rejected || 0) > 0) {
        lines.push(`文件占位 ${this.formatNumber(fileDecisions.rejected)} · 不计入排除人脸`);
      }
      return lines;
    },
    trainingEventLines() {
      const labels = {
        started: "开始",
        paused: "暂停",
        resumed: "继续",
        completed: "完成",
        failed: "失败",
        cancelled: "取消",
      };
      return (this.latestTrainingEvents || []).slice(0, 4).map((event) => {
        const completed = this.formatNumber(event.completed_files || 0);
        const selected = this.formatNumber(event.selected_faces || 0);
        const rejected = this.formatNumber(event.rejected_faces || 0);
        return `${labels[event.event] || event.event} ${completed} 文件 · 采用 ${selected} · 排除 ${rejected}`;
      });
    },
    trainingLockLine() {
      const lock = this.latestTrainingLock || {};
      const status = String(lock.status || "").trim();
      if (!status) {
        return "";
      }
      const pid = lock.pid ? `pid ${lock.pid}` : "";
      const run = lock.run_id ? `run ${this.shortRunId(lock.run_id)}` : "";
      const root = lock.root ? `root ${lock.root}` : "";
      const parts = [pid, run, root].filter(Boolean).join(" · ");
      if (status === "running") {
        return `training lock running${parts ? " · " + parts : ""}`;
      }
      if (status === "released") {
        const releasedAt = lock.released_at ? this.formatTime(lock.released_at) : "";
        return `training lock released${releasedAt ? " · " + releasedAt : ""}`;
      }
      if (lock.error) {
        return `training lock unreadable · ${lock.error}`;
      }
      return `training lock ${status}${parts ? " · " + parts : ""}`;
    },
    trainingLogTailLines() {
      const lines = Array.isArray(this.latestTrainingLog?.lines) ? this.latestTrainingLog.lines : [];
      return lines.slice(-4).map((line) => String(line || "").trim()).filter(Boolean);
    },
    trainingProgressPercent() {
      const total = Number(this.latestTrainingRun?.total_files || 0);
      if (!total) {
        return 0;
      }
      const completed = Number(this.latestTrainingRun?.completed_files || 0);
      return Math.max(0, Math.min(100, Math.round((completed / total) * 100)));
    },
    trainingPreflightSummary() {
      if (!this.trainingRoot.trim()) {
        return "训练预检：等待训练目录";
      }
      const item = this.trainingPreflight;
      if (!item) {
        return "训练预检：尚未检查";
      }
      const holdoutLine = (() => {
        if (!item.exclude_holdout_manifest) {
          return "";
        }
        if (item.holdout_error) {
          return ` · holdout 异常：${item.holdout_error}`;
        }
        if (!item.holdout_applied) {
          return "";
        }
        const excluded = Number(item.excluded_holdout_files || 0);
        const remaining = Number(item.training_file_count ?? item.post_holdout_files ?? 0);
        return ` · 已排除 holdout ${this.formatNumber(excluded)} 文件，训练集 ${this.formatNumber(remaining)} 文件`;
      })();
      if (!item.exists) {
        return `训练预检：目录不存在${holdoutLine}`;
      }
      if (!item.allowed && item.reason === "holdout_missing") {
        return "训练预检：holdout 清单不存在";
      }
      if (!item.allowed && item.holdout_error) {
        return `训练预检：holdout 异常 · ${item.holdout_error}`;
      }
      if (!item.allowed && item.reason === "missing_smoke_test") {
        return `训练预检：需先完成 30 文件以内小样本烟测${holdoutLine}`;
      }
      if (!item.allowed && item.reason === "missing_representative_smoke_test") {
        const latest = item.latest_smoke_candidate || {};
        const covered = Number(latest.label_count || 0);
        const required = Number(item.smoke_required_label_count || 0);
        const coverage = required ? ` · 当前 smoke 覆盖 ${this.formatNumber(covered)}/${this.formatNumber(required)} 人物` : "";
        return `训练预检：需先完成跨人物均衡烟测${coverage}${holdoutLine}`;
      }
      if (!item.requires_smoke) {
        return `训练预检：小样本训练可启动${holdoutLine}`;
      }
      const run = item.smoke_run;
      return `训练预检：全量训练已解锁 · smoke ${this.shortRunId(run?.id)}${holdoutLine}`;
    },
    trainingPreflightSamplingSummary() {
      const item = this.trainingPreflight;
      if (!item || !item.exists) {
        return "";
      }
      const files = Number(item.training_file_count ?? item.post_holdout_files ?? 0);
      const labels = Number(item.training_label_count ?? item.post_holdout_label_count ?? 0);
      if (!files && !labels) {
        return "";
      }
      const method = item.training_sampling_method === "balanced_by_label" ? "跨人物均衡" : "全部文件";
      const parts = [`抽样：${method}`];
      if (files) parts.push(`${this.formatNumber(files)} 文件`);
      if (labels) parts.push(`${this.formatNumber(labels)} 人物`);
      return parts.join(" · ");
    },
    trainingPreflightSelectedLabels() {
      const labels = Array.isArray(this.trainingPreflight?.training_selected_labels)
        ? this.trainingPreflight.training_selected_labels
        : [];
      return labels.map((label) => String(label || "").trim()).filter(Boolean).slice(0, 36);
    },
    trainingPreflightHiddenLabelCount() {
      const labels = Array.isArray(this.trainingPreflight?.training_selected_labels)
        ? this.trainingPreflight.training_selected_labels
        : [];
      return Math.max(0, labels.length - this.trainingPreflightSelectedLabels.length);
    },
    trainingHoldoutSummary() {
      if (!this.holdoutManifest) {
        return "训练 holdout：未选择，后续同源评估只能作为烟测";
      }
      const item = this.currentHoldoutReport;
      if (!item) {
        return `训练 holdout：会排除 ${this.holdoutManifest}`;
      }
      const selectedLabels = item.selected_label_count ?? item.label_count ?? 0;
      return `训练 holdout：会排除 ${item.name || this.holdoutManifest} · ${this.formatNumber(item.selected_files || 0)} 文件 · ${this.formatNumber(selectedLabels)} 人物`;
    },
    trainingCanPause() {
      return this.latestTrainingRun?.status === "running";
    },
    trainingCanResume() {
      return this.latestTrainingRun?.status === "paused";
    },
    trainingCanCancel() {
      return ["pending", "running", "paused"].includes(this.latestTrainingRun?.status || "");
    },
    latestEvaluationReport() {
      return this.evaluationReports[0] || null;
    },
    latestCalibrationReport() {
      return this.calibrationReports.find((report) => report?.usable_evidence !== false) || this.calibrationReports[0] || null;
    },
    currentHoldoutReport() {
      return this.holdoutReports.find((item) => item.path === this.holdoutManifest || item.name === this.holdoutManifest) || null;
    },
    holdoutSummary() {
      const item = this.currentHoldoutReport;
      if (!item) {
        return "暂无 holdout 清单";
      }
      const selectedLabels = item.selected_label_count ?? item.label_count ?? 0;
      const totalLabels = item.label_count && selectedLabels !== item.label_count ? ` / ${this.formatNumber(item.label_count)} 总人物` : "";
      const sourceLimit = item.source_max_files ? ` · 源上限 ${this.formatNumber(item.source_max_files)}` : "";
      const limited = item.selection_limit_applied ? ` · 已均衡截断自 ${this.formatNumber(item.pre_limit_selected_files || 0)} 文件` : "";
      return `${this.formatNumber(item.selected_files || 0)} 文件 · ${this.formatNumber(selectedLabels)} 人物${totalLabels}${sourceLimit}${limited}`;
    },
    evaluationSummary() {
      const report = this.latestEvaluationReport;
      if (!report) {
        return "暂无评估报告";
      }
      const summary = report.summary || {};
      return `准确 ${this.formatPercent(summary.accuracy)} · unknown ${this.formatPercent(summary.unknown_rate)} · 误识别 ${this.formatPercent(summary.misidentify_rate)}`;
    },
    calibrationSummary() {
      const report = this.latestCalibrationReport;
      if (!report) {
        return "暂无校准报告";
      }
      const recommended = report.recommended || {};
      const safety = report.safety_candidate || {};
      const hard = report.hard_negative_candidate || {};
      const hardText = hard.evaluated
        ? ` · hard negative wrong ${this.formatNumber(hard.wrong || 0)} / unknown ${this.formatPercent(hard.unknown_rate)}`
        : "";
      const safetyText = safety.threshold != null
        ? ` · 安全候选 ${safety.threshold}/${safety.margin} wrong ${this.formatNumber(safety.wrong || 0)}`
        : "";
      return `阈值 ${recommended.threshold ?? "--"} · margin ${recommended.margin ?? "--"} · 准确 ${this.formatPercent(recommended.accuracy)}${hardText}${safetyText}`;
    },
    evaluationTrustClass() {
      return this.reportTrustClass(this.latestEvaluationReport);
    },
    evaluationTrustText() {
      return this.reportTrustText(this.latestEvaluationReport);
    },
    calibrationTrustClass() {
      return this.reportTrustClass(this.latestCalibrationReport);
    },
    calibrationTrustText() {
      return this.reportTrustText(this.latestCalibrationReport);
    },
    calibrationQualityGateStatus() {
      const gate = this.latestCalibrationReport?.quality_gate || {};
      return String(gate.status || "").trim().toLowerCase();
    },
    latestCalibrationApplyDisabledReason() {
      const report = this.latestCalibrationReport;
      if (!report) {
        return "暂无可应用的校准报告";
      }
      const status = this.calibrationQualityGateStatus;
      if (!status) {
        return "校准报告缺少质量门结果，请重新校准后再应用";
      }
      if (["unsafe", "needs_review", "insufficient_data"].includes(status)) {
        const gate = report.quality_gate || {};
        const message = gate.message ? `：${gate.message}` : "";
        return `校准报告质量门为 ${status}${message}，请先复核混淆人物并重新校准`;
      }
      return "";
    },
    canApplyLatestCalibration() {
      return !!this.latestCalibrationReport && !this.latestCalibrationApplyDisabledReason;
    },
    latestHardNegativeCandidateDisabledReason() {
      const report = this.latestCalibrationReport;
      if (!report) {
        return "暂无可导出的 hard negative 候选";
      }
      const hard = report.hard_negative_candidate || {};
      if (!hard || Number(hard.evaluated || 0) <= 0) {
        return "校准报告没有 hard negative 候选";
      }
      if (Number(hard.wrong || 0) > 0) {
        return `hard negative 候选仍有 ${this.formatNumber(hard.wrong || 0)} 个误识别`;
      }
      const reportVersion = report.index_model_version || "";
      const currentVersion = this.faceModel?.model_version || this.faceModelReadiness?.model?.model_version || "";
      if (reportVersion && currentVersion && reportVersion !== currentVersion) {
        return "校准报告不是当前模型版本";
      }
      return "";
    },
    canExportHardNegativeCandidate() {
      return !!this.latestCalibrationReport && !this.latestHardNegativeCandidateDisabledReason;
    },
    evaluationDetailLines() {
      const report = this.latestEvaluationReport;
      if (!report) {
        return [];
      }
      const summary = report.summary || {};
      const lines = [];
      lines.push(`模型 ${this.shortModelVersion(report.index_model_version)} · ${report.index_model_type || "unknown"}`);
      const engineLine = this.reportEngineLine(report);
      if (engineLine) {
        lines.push(engineLine);
      }
      if (report.evaluation_mode === "holdout_manifest") {
        lines.push(this.reportHoldoutDetailLine(report));
        const mismatchLine = this.reportHoldoutCurrentMismatchLine(report);
        if (mismatchLine) {
          lines.push(mismatchLine);
        }
        lines.push(this.reportHoldoutProvenanceLine(report));
      }
      lines.push(`样本 ${this.formatNumber(summary.evaluated || 0)} / ${this.formatNumber(summary.files || 0)} · 阈值 ${report.threshold ?? "--"}`);
      const confusions = Array.isArray(report.top_confusions) ? report.top_confusions : [];
      if (confusions.length) {
        lines.push(`混淆 ${confusions.map((item) => `${item.expected}→${item.predicted}×${item.count}`).join("；")}`);
      } else if (Number(summary.evaluated || 0) > 0) {
        lines.push("混淆 暂无");
      }
      const risks = [];
      if (Number(report.low_quality_count || 0) > 0) {
        risks.push(`低质量 ${this.formatNumber(report.low_quality_count)}`);
      }
      if (Number(report.too_few_sample_count || 0) > 0) {
        risks.push(`样本少 ${this.formatNumber(report.too_few_sample_count)}人`);
      }
      if (risks.length) {
        lines.push(`提示 ${risks.join(" · ")}`);
      }
      const gate = report.quality_gate || {};
      if (gate.status) {
        lines.push(`质量门 ${gate.status} · ${gate.message || ""}`);
      }
      const actions = Array.isArray(report.top_action_items) ? report.top_action_items : [];
      if (actions.length) {
        lines.push(`建议 ${actions.slice(0, 2).map((item) => item.message || item.type).join("；")}`);
      }
      return lines;
    },
    calibrationDetailLines() {
      const report = this.latestCalibrationReport;
      if (!report) {
        return [];
      }
      const summary = report.summary || {};
      const lines = [];
      lines.push(`模型 ${this.shortModelVersion(report.index_model_version)} · 默认 ${report.default_threshold ?? "--"} / ${report.default_margin ?? "--"}`);
      const engineLine = this.reportEngineLine(report);
      if (engineLine) {
        lines.push(engineLine);
      }
      if (report.evaluation_mode === "holdout_manifest") {
        lines.push(this.reportHoldoutDetailLine(report));
        const mismatchLine = this.reportHoldoutCurrentMismatchLine(report);
        if (mismatchLine) {
          lines.push(mismatchLine);
        }
        lines.push(this.reportHoldoutProvenanceLine(report));
      }
      lines.push(`样本 ${this.formatNumber(summary.evaluated || 0)} / ${this.formatNumber(summary.files || 0)} · 网格 ${this.formatNumber(report.grid_result_count || 0)}`);
      const safety = report.safety_candidate || null;
      const minimumRisk = report.minimum_risk_candidate || null;
      if (safety) {
        lines.push(`安全候选 阈值 ${safety.threshold ?? "--"} · margin ${safety.margin ?? "--"} · unknown ${this.formatPercent(safety.unknown_rate)} · wrong ${this.formatNumber(safety.wrong || 0)}`);
      } else if (minimumRisk) {
        lines.push(`最低风险 阈值 ${minimumRisk.threshold ?? "--"} · margin ${minimumRisk.margin ?? "--"} · wrong ${this.formatNumber(minimumRisk.wrong || 0)} · unknown ${this.formatPercent(minimumRisk.unknown_rate)}`);
      }
      const hard = report.hard_negative_candidate || null;
      if (hard) {
        lines.push(`hard negative 候选 wrong ${this.formatNumber(hard.wrong || 0)} · unknown ${this.formatPercent(hard.unknown_rate)} · 人物阈值 ${this.formatNumber(report.hard_negative_threshold_count || hard.threshold_count || 0)}`);
      }
      const risks = [];
      if (Number(report.suggested_person_threshold_count || 0) > 0) {
        risks.push(`人物阈值 ${this.formatNumber(report.suggested_person_threshold_count)}`);
      }
      if (Number(report.low_quality_count || 0) > 0) {
        risks.push(`低质量 ${this.formatNumber(report.low_quality_count)}`);
      }
      if (Number(report.too_few_sample_count || 0) > 0) {
        risks.push(`样本少 ${this.formatNumber(report.too_few_sample_count)}人`);
      }
      if (risks.length) {
        lines.push(`提示 ${risks.join(" · ")}`);
      }
      const gate = report.quality_gate || {};
      if (gate.status) {
        lines.push(`质量门 ${gate.status} · ${gate.message || ""}`);
      }
      const actions = Array.isArray(report.top_action_items) ? report.top_action_items : [];
      if (actions.length) {
        lines.push(`建议 ${actions.slice(0, 2).map((item) => item.message || item.type).join("；")}`);
      }
      return lines;
    },
    evaluationComparisonSummary() {
      if (!this.evaluationComparison) {
        return "尚未比较";
      }
      const metrics = this.evaluationComparison.metrics || {};
      const accuracy = this.formatSignedPercent(metrics.accuracy_delta);
      const unknown = this.formatSignedPercent(metrics.unknown_rate_delta);
      const wrong = this.formatSignedPercent(metrics.misidentify_rate_delta);
      return `${this.evaluationVerdictText(this.evaluationComparison.verdict)} · 准确 ${accuracy} · unknown ${unknown} · 误识别 ${wrong}`;
    },
    evaluationComparisonClass() {
      const verdict = this.evaluationComparison?.verdict;
      if (verdict === "candidate_better") return "current";
      if (verdict === "candidate_worse") return "stale";
      if (verdict === "mixed") return "reviewing";
      return "missing";
    },
    evaluationComparisonBaselineVersion() {
      const version = this.evaluationComparison?.baseline_model?.model_version;
      return typeof version === "string" ? version : "";
    },
    evaluationComparisonCandidateVersion() {
      const version = this.evaluationComparison?.candidate_model?.model_version;
      return typeof version === "string" ? version : "";
    },
    canRestoreComparisonBaseline() {
      if (!this.evaluationComparison || this.evaluationComparison.verdict !== "candidate_worse") {
        return false;
      }
      const baselineVersion = this.evaluationComparisonBaselineVersion;
      const candidateVersion = this.evaluationComparisonCandidateVersion;
      const currentVersion = this.faceModel?.model_version || this.faceModelReadiness?.model?.model_version || "";
      if (!baselineVersion || !candidateVersion || !currentVersion) {
        return false;
      }
      if (candidateVersion !== currentVersion || baselineVersion === currentVersion) {
        return false;
      }
      return this.faceModelVersions.some((item) => item.model_version === baselineVersion);
    },
    evaluationComparisonMetricRows() {
      if (!this.evaluationComparison) {
        return [];
      }
      const metrics = this.evaluationComparison.metrics || {};
      return [
        { label: "准确率变化", value: this.formatSignedPercent(metrics.accuracy_delta), good: Number(metrics.accuracy_delta || 0) >= 0 },
        { label: "unknown 变化", value: this.formatSignedPercent(metrics.unknown_rate_delta), good: Number(metrics.unknown_rate_delta || 0) <= 0 },
        { label: "误识别变化", value: this.formatSignedPercent(metrics.misidentify_rate_delta), good: Number(metrics.misidentify_rate_delta || 0) <= 0 },
      ];
    },
    evaluationComparisonActionItems() {
      if (!this.evaluationComparison) {
        return [];
      }
      return Array.isArray(this.evaluationComparison.action_items) ? this.evaluationComparison.action_items.slice(0, 4) : [];
    },
    evaluationComparisonModelLine() {
      if (!this.evaluationComparison) {
        return "";
      }
      const baseline = this.evaluationComparison.baseline_model || {};
      const candidate = this.evaluationComparison.candidate_model || {};
      return `${this.shortModelVersion(baseline.model_version)} → ${this.shortModelVersion(candidate.model_version)}`;
    },
    selectedFaceModelVersionDetail() {
      if (this.faceModelVersionDetail?.model_version === this.restoreModelVersion) {
        return this.faceModelVersionDetail;
      }
      return this.faceModelVersions.find((item) => item.model_version === this.restoreModelVersion) || null;
    },
    selectedFaceModelVersionState() {
      return this.selectedFaceModelVersionDetail?.evidence_state || {};
    },
    selectedFaceModelVersionStateClass() {
      if (this.restoreModelVersion === this.faceModel?.model_version) {
        return "current";
      }
      const state = this.selectedFaceModelVersionState.state || "";
      if (state === "favorable") {
        return "current";
      }
      if (state === "watch") {
        return "stale";
      }
      return "missing";
    },
    selectedFaceModelVersionStateText() {
      if (this.restoreModelVersion === this.faceModel?.model_version) {
        return "当前";
      }
      return this.selectedFaceModelVersionState.label || "可恢复";
    },
    restoreModelVersionConfirmText() {
      const lines = [
        `确认恢复模型版本 ${this.restoreModelVersion}？`,
        "当前版本会保留在版本目录中。",
      ];
      const state = this.selectedFaceModelVersionState;
      if (state?.label) {
        lines.push(`证据状态：${state.label}`);
      }
      const reasons = Array.isArray(state?.reasons) ? state.reasons.slice(0, 3) : [];
      for (const reason of reasons) {
        lines.push(`- ${reason}`);
      }
      if (state?.blocking) {
        lines.push("注意：该版本证据存在阻断项，确认后会作为显式 override 恢复。");
      }
      const detailLines = this.selectedFaceModelVersionLines.filter((line) => !String(line).startsWith("正在读取")).slice(0, 6);
      if (detailLines.length) {
        lines.push("版本摘要：");
        for (const line of detailLines) {
          lines.push(`- ${line}`);
        }
      }
      return lines.join("\n");
    },
    selectedFaceModelVersionLines() {
      const detail = this.selectedFaceModelVersionDetail;
      if (!this.restoreModelVersion) {
        return [];
      }
      if (this.faceModelVersionLoading) {
        return ["正在读取版本证据..."];
      }
      if (!detail) {
        return ["暂无版本证据"];
      }
      if (detail.error) {
        return [`读取失败：${detail.error}`];
      }
      const lines = [];
      const people = this.formatNumber(detail.person_count || 0);
      const prototypes = this.formatNumber(detail.prototype_count || 0);
      const vectorDim = detail.vector_dim || 512;
      lines.push(`${people} 人物 · ${prototypes} prototype · ${vectorDim} 维`);
      const threshold = detail.default_threshold ?? "--";
      const margin = detail.default_margin ?? "--";
      lines.push(`阈值 ${threshold} · margin ${margin} · ${detail.model_type || "unknown"}`);
      const integrity = detail.integrity || {};
      if (integrity.ok) {
        const indexSize = integrity.index?.size ? ` · ${this.formatBytes(integrity.index.size)}` : "";
        lines.push(`完整性 OK · index ${this.shortHash(integrity.index?.sha256)}${indexSize} · manifest ${this.shortHash(integrity.manifest?.sha256)}`);
      } else if (integrity.index || integrity.manifest) {
        lines.push("完整性异常：索引或 manifest 文件缺失/为空");
      }
      const validation = detail.validation || {};
      if (validation.ok) {
        lines.push("结构校验 OK · NPZ/manifest 可恢复");
      } else if (Array.isArray(validation.errors) && validation.errors.length) {
        lines.push(`结构异常：${validation.errors.slice(0, 3).join("、")}`);
      }
      const sourceRun = detail.source_run_id ? `run ${this.shortRunId(detail.source_run_id)}` : (detail.source_mode || "database");
      const sourceFaces = detail.source_selected_faces || detail.source_face_count || 0;
      const sourceStatus = detail.source_status ? ` · ${detail.source_status}` : "";
      lines.push(`来源 ${sourceRun}${sourceStatus} · 样本 ${this.formatNumber(sourceFaces)} 人脸`);
      if (detail.strict_holdout_source) {
        lines.push(`严格 holdout · 已排除 ${this.formatNumber(detail.excluded_holdout_files || 0)} 文件`);
      }
      const topPeople = Array.isArray(detail.top_people) ? detail.top_people.slice(0, 3).map((item) => item.name).filter(Boolean) : [];
      if (topPeople.length) {
        lines.push(`样本最多：${topPeople.join("、")}`);
      }
      const preview = detail.restore_preview || {};
      if (preview.available === false) {
        lines.push("影响预览：暂无当前版本 manifest");
      } else if (preview.available) {
        if (preview.is_current) {
          lines.push("影响预览：已是当前生产版本");
        } else {
          const currentVersion = preview.current_model_version ? this.shortModelVersion(preview.current_model_version) : "--";
          const selectedVersion = detail.model_version ? this.shortModelVersion(detail.model_version) : "--";
          const personDelta = this.formatSignedNumber(preview.person_count_delta);
          const prototypeDelta = this.formatSignedNumber(preview.prototype_count_delta);
          const sourceDelta = this.formatSignedNumber(preview.source_face_count_delta);
          const currentState = preview.current_evidence_state?.label || "--";
          lines.push(`恢复影响：当前 ${currentVersion} → 选中 ${selectedVersion} · 人物 ${personDelta} · prototype ${prototypeDelta}`);
          lines.push(`样本差异：${sourceDelta} 人脸 · 当前证据 ${currentState}`);
          if (preview.comparison_against_current) {
            lines.push("比较关系：最近比较报告正好覆盖当前版本与选中版本");
          }
        }
      }
      const classifierPreviewLine = this.classifierRestorePreviewLine(detail.classifier_restore_preview);
      if (classifierPreviewLine) {
        lines.push(classifierPreviewLine);
      }
      const reports = detail.reports || {};
      const evaluation = reports.evaluation || null;
      if (evaluation?.summary) {
        const summary = evaluation.summary || {};
        const gate = evaluation.quality_gate?.status || "unknown";
        lines.push(`评估 ${gate} · 准确 ${this.formatPercent(summary.accuracy)} · unknown ${this.formatPercent(summary.unknown_rate)} · 误识别 ${this.formatPercent(summary.misidentify_rate)}`);
      }
      const calibration = reports.calibration || null;
      if (calibration?.recommended) {
        const recommended = calibration.recommended || {};
        const gate = calibration.quality_gate?.status || "unknown";
        lines.push(`校准 ${gate} · 阈值 ${recommended.threshold ?? "--"} · margin ${recommended.margin ?? "--"} · 准确 ${this.formatPercent(recommended.accuracy)}`);
      }
      const comparison = reports.comparison || null;
      if (comparison?.metrics) {
        const role = comparison.role === "baseline" ? "基线" : "候选";
        const metrics = comparison.metrics || {};
        lines.push(`比较 ${this.evaluationVerdictText(comparison.verdict)} · 作为${role} · 准确 ${this.formatSignedPercent(metrics.accuracy_delta)} · unknown ${this.formatSignedPercent(metrics.unknown_rate_delta)}`);
      }
      return lines;
    },
    selectedClassifierVersionDetail() {
      if (this.classifierVersionDetail?.classifier_version === this.restoreClassifierVersion) {
        return this.classifierVersionDetail;
      }
      return this.classifierVersions.find((item) => item.classifier_version === this.restoreClassifierVersion) || null;
    },
    selectedClassifierVersionStateClass() {
      const detail = this.selectedClassifierVersionDetail;
      if (!detail) {
        return "missing";
      }
      if (detail.classifier_version === this.faceModel?.classifier?.classifier_version && detail.usable) {
        return "current";
      }
      return detail.usable ? "current" : "stale";
    },
    selectedClassifierVersionStateText() {
      const detail = this.selectedClassifierVersionDetail;
      if (!detail) {
        return "未读取";
      }
      if (detail.classifier_version === this.faceModel?.classifier?.classifier_version) {
        return detail.usable ? "当前可用" : "当前需重训";
      }
      return detail.usable ? "可恢复" : "不兼容";
    },
    selectedClassifierVersionLines() {
      const detail = this.selectedClassifierVersionDetail;
      if (!this.restoreClassifierVersion) {
        return [];
      }
      if (this.classifierVersionLoading) {
        return ["正在读取分类器版本..."];
      }
      if (!detail) {
        return ["暂无分类器版本信息"];
      }
      if (detail.error) {
        return [`读取失败：${detail.error}`];
      }
      const lines = [];
      const people = this.formatNumber(detail.person_count || 0);
      const samples = this.formatNumber(detail.sample_count || 0);
      lines.push(`${detail.model_type || "classifier"} · ${people} 人物 · ${samples} 样本`);
      const compatibility = detail.compatibility_reason || "unknown";
      const sourceIndex = detail.face_index_model_version ? this.shortModelVersion(detail.face_index_model_version) : "unknown";
      const currentIndex = detail.face_index_current_model_version ? this.shortModelVersion(detail.face_index_current_model_version) : "unknown";
      lines.push(`face_index ${sourceIndex} / 当前 ${currentIndex} · ${compatibility}`);
      if (detail.status) {
        lines.push(`状态 ${detail.status} · ${detail.classifier_size ? this.formatBytes(detail.classifier_size) : "无模型文件"}`);
      }
      const integrity = detail.integrity || {};
      if (integrity.ok) {
        const classifierSize = integrity.classifier?.size ? ` · ${this.formatBytes(integrity.classifier.size)}` : "";
        lines.push(`完整性 OK · classifier ${this.shortHash(integrity.classifier?.sha256)}${classifierSize} · manifest ${this.shortHash(integrity.manifest?.sha256)}`);
      } else if (integrity.classifier || integrity.manifest) {
        lines.push("完整性异常：分类器或 manifest 文件缺失/为空");
      }
      const validation = detail.validation || {};
      if (validation.ok) {
        lines.push("结构校验 OK · classifier/manifest 可恢复");
      } else if (Array.isArray(validation.errors) && validation.errors.length) {
        lines.push(`结构异常：${validation.errors.slice(0, 3).join("、")}`);
      }
      const topPeople = Array.isArray(detail.top_people) ? detail.top_people.slice(0, 4).map((item) => `${item.name || item.cluster_id}(${item.sample_count || 0})`) : [];
      if (topPeople.length) {
        lines.push(`样本最多：${topPeople.join("、")}`);
      }
      return lines;
    },
    restoreClassifierVersionConfirmText() {
      const detail = this.selectedClassifierVersionDetail || {};
      const lines = [
        `确认恢复分类器版本 ${this.restoreClassifierVersion}？`,
        "当前分类器会先保留为一个本地版本快照。",
        "这只会替换 data/face_model 里的分类器文件，不会写数据库，也不会修改原始照片。",
      ];
      for (const line of this.selectedClassifierVersionLines.slice(0, 5)) {
        lines.push(`- ${line}`);
      }
      if (!detail.usable) {
        lines.push("注意：该版本与当前 face_index 不兼容，恢复后仍会被标记为不可用，除非同时恢复对应 face_index 或重新训练。");
      }
      return lines.join("\n");
    },
    restoreClassifierDryRunLines(result) {
      if (!result) {
        return ["预检未返回结果"];
      }
      const lines = [
        `将恢复分类器 ${result.restored_classifier_version || this.restoreClassifierVersion}`,
        `当前分类器 ${result.previous_classifier_version || "--"} 会保留为本地版本快照`,
        `face_index ${result.face_index_model_version || "unknown"} / 当前 ${result.face_index_current_model_version || "unknown"} · ${result.compatibility_reason || "unknown"}`,
      ];
      const sourceIntegrity = result.source_integrity || {};
      const classifierHash = sourceIntegrity.classifier?.sha256 || "";
      const manifestHash = sourceIntegrity.manifest?.sha256 || "";
      if (classifierHash || manifestHash) {
        lines.push(`源文件 SHA256 ${this.shortHash(classifierHash)} / ${this.shortHash(manifestHash)}`);
      }
      const sourceValidation = result.source_validation || {};
      if (sourceValidation.ok) {
        lines.push("源结构校验 OK");
      } else if (Array.isArray(sourceValidation.errors) && sourceValidation.errors.length) {
        lines.push(`源结构异常：${sourceValidation.errors.slice(0, 3).join("、")}`);
      }
      return lines;
    },
  },
  watch: {
    currentClusterId(value) {
      storage.set("fam.currentCluster", value);
    },
    page(value) {
      storage.set("fam.page", value);
    },
    search(value) {
      storage.set("fam.search", value);
    },
    scanRoot() {
      this.scanPreflight = null;
    },
    trainingRoot() {
      this.trainingPreflight = null;
    },
    trainingAssignMode(value) {
      storage.set("fam.trainingAssignMode", value);
    },
    trainingMaxFiles(value) {
      storage.set("fam.trainingMaxFiles", value);
      this.trainingPreflight = null;
    },
    trainingSafeMode(value) {
      storage.set("fam.trainingSafeMode", value ? "1" : "0");
    },
    evaluationMaxFiles(value) {
      storage.set("fam.evaluationMaxFiles", value);
    },
    evaluationModelVersion(value) {
      storage.set("fam.evaluationModelVersion", value || "current");
    },
    holdoutManifest() {
      this.trainingPreflight = null;
    },
    holdoutSourceMaxFiles(value) {
      storage.set("fam.holdoutSourceMaxFiles", value || "");
    },
    holdoutRatio(value) {
      storage.set("fam.holdoutRatio", value || "");
    },
    holdoutPerPerson(value) {
      storage.set("fam.holdoutPerPerson", value || "");
    },
    restoreModelVersion(value) {
      storage.set("fam.restoreModelVersion", value || "");
      this.loadSelectedFaceModelVersionDetail(value);
    },
    restoreClassifierVersion(value) {
      storage.set("fam.restoreClassifierVersion", value || "");
      this.loadSelectedClassifierVersionDetail(value);
    },
    evaluationBaseline(value) {
      storage.set("fam.evaluationBaseline", value);
    },
    evaluationCandidate(value) {
      storage.set("fam.evaluationCandidate", value);
    },
    faceModelReviewDirty(value) {
      storage.set("fam.faceModelReviewDirty", value ? "1" : "0");
    },
    faceModelReviewLastAction(value) {
      storage.set("fam.faceModelReviewLastAction", value || "");
    },
    pendingFaceModelExportTaskId(value) {
      storage.set("fam.pendingFaceModelExportTaskId", value || "");
    },
    pendingClassifierTaskId(value) {
      storage.set("fam.pendingClassifierTaskId", value || "");
    },
    pendingEvaluationTaskId(value) {
      storage.set("fam.pendingEvaluationTaskId", value || "");
    },
    pendingCalibrationTaskId(value) {
      storage.set("fam.pendingCalibrationTaskId", value || "");
    },
    classifierType(value) {
      storage.set("fam.classifierType", value);
    },
    galleryMode(value) {
      storage.set("fam.galleryMode", value);
    },
    qualityFilter(value) {
      storage.set("fam.qualityFilter", value);
    },
    reviewQueueKind(value) {
      storage.set("fam.reviewQueueKind", value);
    },
    pendingFaceQueueKind(value) {
      storage.set("fam.pendingFaceQueueKind", value);
    },
    pendingFaceModelFilter(value) {
      storage.set("fam.pendingFaceModelFilter", value);
    },
    faceModelConfusionFilter(value) {
      storage.set("fam.faceModelConfusionFilter", value || "unreviewed");
    },
    faceModelConfusionSuggestionFilter(value) {
      storage.set("fam.faceModelConfusionSuggestionFilter", value || "all");
    },
    faceModelTargetConfusionKey(value) {
      storage.set("fam.faceModelTargetConfusionKey", value || "");
    },
    pendingFaceAutoNext(value) {
      storage.set("fam.pendingFaceAutoNext", value ? "1" : "0");
    },
    reviewQueueActive(value) {
      storage.set("fam.reviewQueueActive", value ? "1" : "0");
    },
    reviewQueueCurrentId(value) {
      storage.set("fam.reviewQueueCurrentId", value || "");
    },
  },
  async mounted() {
    if (this.unlocked) {
      await this.bootstrap();
    }
    window.addEventListener("beforeunload", this.saveScroll);
  },
  methods: {
    async bootstrap() {
      const startupLink = this.consumeStartupLink();
      if (startupLink.cluster) {
        this.currentClusterId = startupLink.cluster;
        this.page = startupLink.page || 1;
        this.qualityFilter = startupLink.quality || "all";
        if (startupLink.search !== null) {
          this.search = startupLink.search;
        }
      }
      await this.loadStatus();
      await this.loadLibraries();
      this.wizardVisible = (this.status?.media || 0) === 0 && storage.get("fam.wizardDone", "0") !== "1";
      await this.loadWorkbench();
      if (this.reviewQueueActive) {
        await this.loadReviewQueue(this.reviewQueueKind);
      }
      await this.loadClusters();
      await this.loadFaces(true);
      await this.loadClusterDetail();
      await this.loadOperations();
      await this.loadBackups();
      await this.loadFaceModelStatus();
      await Promise.allSettled([
        this.loadFaceModelConfusions(),
        this.loadFaceModelVersions(),
        this.loadFaceModelEvents(),
        this.loadClassifierVersions(),
        this.loadClassifierEvents(),
        this.loadTrainingRunStatus(),
        this.loadHoldoutManifests(),
        this.loadEvaluationReports(),
        this.loadEvaluationComparisons(),
        this.loadCalibrationReports(),
        this.loadFaceModelReadiness(),
        this.loadFaceModelClassificationGate(),
        this.loadFaceModelQualityPlan(),
        this.loadFaceModelQualityPlanExports(),
        this.loadFaceModelReviewTodoExports(),
        this.loadFaceModelReviewProgress(),
        this.loadFaceModelReviewProgressExports(),
        this.loadFaceModelConfusionReportExports(),
        this.loadFaceModelConfusionDecisionExports(),
        this.loadFaceModelRepairQueue(),
        this.loadSystemDiagnostics(),
      ]);
      this.openEvents();
      if (!this.pollTimer) {
        this.pollTimer = setInterval(this.loadLatestTask, 2000);
      }
      await this.applyStartupLink(startupLink);
    },
    consumeStartupLink() {
      const params = new URLSearchParams(window.location.search || "");
      const cluster = (params.get("cluster") || params.get("person") || "").trim();
      const quality = (params.get("quality") || "").trim();
      const search = params.has("q") ? (params.get("q") || "") : (params.has("search") ? (params.get("search") || "") : null);
      const pageValue = Number(params.get("page") || "1");
      const open = (params.get("open") || "").trim();
      if (cluster || quality || search !== null || open || params.has("page")) {
        window.history.replaceState(null, "", window.location.pathname);
      }
      return {
        cluster,
        quality: quality || null,
        search,
        page: Number.isFinite(pageValue) && pageValue > 0 ? Math.floor(pageValue) : 1,
        open,
      };
    },
    async applyStartupLink(link) {
      if (!link || !link.open) {
        return;
      }
      if (link.open === "confusions") {
        await this.openFaceModelConfusionDialog({ clusterId: link.cluster || this.currentClusterId });
      } else if (link.open === "review_queue") {
        await this.openCurrentReviewQueue();
      } else if (link.open === "pending_faces") {
        await this.openPendingFaceQueue();
      }
    },
    pressCalc(key) {
      if (key === "C") {
        this.calcDisplay = "0";
        return;
      }
      if (key === "DEL") {
        this.calcDisplay = this.calcDisplay.length > 1 ? this.calcDisplay.slice(0, -1) : "0";
        return;
      }
      if (key === "=") {
        this.submitCalculator();
        return;
      }
      if (this.calcDisplay === "0" || this.calcDisplay === "Error") {
        this.calcDisplay = key;
      } else {
        this.calcDisplay += key;
      }
    },
    async submitCalculator() {
      const code = this.calcDisplay.trim();
      try {
        const result = await this.api("/api/auth/unlock", {
          method: "POST",
          body: JSON.stringify({ code }),
        });
        if (result.ok) {
          localStorage.setItem("fam.unlocked", "1");
          this.unlocked = true;
          await this.bootstrap();
          return;
        }
      } catch (error) {
        this.toast(String(error), "error");
      }
      this.calculateExpression(code);
    },
    calculateExpression(expression) {
      if (!/^[0-9+\-*/().\s]+$/.test(expression)) {
        this.calcDisplay = "Error";
        return;
      }
      try {
        const value = Function(`"use strict"; return (${expression});`)();
        this.calcDisplay = Number.isFinite(value) ? String(value).slice(0, 18) : "Error";
      } catch {
        this.calcDisplay = "Error";
      }
    },
    async api(url, options = {}) {
      const response = await fetch(url, {
        headers: { "Content-Type": "application/json", ...(options.headers || {}) },
        ...options,
      });
      if (!response.ok) {
        const text = await response.text();
        let payload = null;
        try {
          payload = JSON.parse(text);
        } catch (parseError) {
          payload = null;
        }
        const detail = payload?.detail;
        let message = text || response.statusText;
        if (typeof detail === "string") {
          message = detail;
        } else if (detail && typeof detail.message === "string") {
          message = detail.message;
        }
        const error = new Error(message);
        error.status = response.status;
        error.payload = payload;
        throw error;
      }
      return response.json();
    },
    async loadStatus() {
      this.status = await this.api("/api/status");
    },
    async loadSystemDiagnostics(showToast = false) {
      this.systemDiagnosticsBusy = true;
      try {
        this.systemDiagnostics = await this.api("/api/system/diagnostics");
        if (showToast) {
          this.toast(this.systemDiagnosticsSummary, "success");
        }
      } catch (error) {
        if (showToast) {
          this.toast(String(error), "error");
        }
      } finally {
        this.systemDiagnosticsBusy = false;
      }
    },
    async loadWorkbench() {
      this.workbench = await this.api("/api/workbench/summary");
    },
    async loadMixedClusters() {
      const result = await this.api("/api/workbench/mixed-clusters?limit=12");
      this.mixedClusters = result.clusters;
    },
    async loadReviewQueue(kind = "all") {
      const result = await this.api(`/api/workbench/review-queue?kind=${encodeURIComponent(kind)}&limit=40`);
      this.reviewQueueKind = result.kind;
      this.reviewQueue = result.clusters;
    },
    async loadPendingFaceQueue(kind = "all") {
      const filter = this.pendingFaceModelFilter || "all";
      const result = await this.api(`/api/workbench/pending-faces?kind=${encodeURIComponent(kind)}&model_filter=${encodeURIComponent(filter)}&limit=80`);
      this.pendingFaceQueueKind = result.kind;
      this.pendingFaceModelFilter = result.model_filter || filter;
      this.pendingFaceQueue = result.faces || [];
    },
    clearReviewSession() {
      this.reviewQueueActive = false;
      this.reviewQueueCurrentId = "";
    },
    async loadLibraries() {
      const result = await this.api("/api/libraries");
      this.libraries = result.libraries;
    },
    async loadBackups() {
      const result = await this.api("/api/backups");
      this.backups = result.backups;
    },
    async loadFaceModelStatus() {
      this.faceModel = await this.api("/api/face-model/status");
    },
    async loadFaceModelReadiness() {
      this.faceModelReadiness = await this.api("/api/face-model/readiness");
    },
    async loadFaceModelClassificationGate(showToast = false) {
      this.classificationGateBusy = true;
      this.faceModelClassificationGateError = "";
      try {
        this.faceModelClassificationGate = await this.api("/api/face-model/classification-gate?confusion_limit=3");
        if (showToast) {
          this.toast(this.faceModelClassificationGateLine || "Classification gate loaded", this.faceModelClassificationGate.safe_for_blind_auto_classification ? "success" : "warning");
        }
      } catch (error) {
        this.faceModelClassificationGate = null;
        this.faceModelClassificationGateError = `Classification gate read failed: ${String(error).slice(0, 180)}`;
        if (showToast) {
          this.toast(String(error), "error");
        }
      } finally {
        this.classificationGateBusy = false;
      }
    },
    async loadFaceModelQualityPlan(showToast = false) {
      this.faceModelQualityPlanBusy = true;
      this.faceModelQualityPlanError = "";
      try {
        this.faceModelQualityPlan = await this.api("/api/face-model/quality-plan?confusion_limit=3&include_repair_queue=true");
        if (this.faceModelQualityPlan?.repair_queue && !this.faceModelRepairQueue) {
          this.faceModelRepairQueue = this.faceModelQualityPlan.repair_queue;
        }
        await this.loadFaceModelReviewTodo(false);
        await Promise.allSettled([
          this.loadFaceModelReviewProgress(false),
          this.loadFaceModelReviewTodoExports(false),
          this.loadFaceModelReviewProgressExports(false),
          this.loadFaceModelConfusionReportExports(false),
        ]);
        this.setFaceModelTargetConfusionFromPlan();
        if (showToast) {
          this.toast(this.faceModelQualityPlanSummary, "info");
        }
      } catch (error) {
        this.faceModelQualityPlan = null;
        this.setFaceModelTargetConfusionKey("");
        this.faceModelQualityPlanError = `质量计划读取失败：${String(error).slice(0, 180)}`;
        if (showToast) {
          this.toast(String(error), "error");
        }
      } finally {
        this.faceModelQualityPlanBusy = false;
      }
    },
    async loadFaceModelReviewTodo(showToast = false) {
      this.faceModelReviewTodoBusy = true;
      this.faceModelReviewTodoError = "";
      try {
        this.faceModelReviewTodo = await this.api("/api/face-model/review-todo?confusion_limit=5");
        if (showToast && this.faceModelReviewTodoSummary) {
          this.toast(this.faceModelReviewTodoSummary, "info");
        }
      } catch (error) {
        this.faceModelReviewTodo = null;
        this.faceModelReviewTodoError = `Review todo read failed: ${String(error).slice(0, 180)}`;
        if (showToast) {
          this.toast(String(error), "error");
        }
      } finally {
        this.faceModelReviewTodoBusy = false;
      }
    },
    async loadFaceModelReviewTodoExports(showToast = false) {
      this.reviewTodoExportsBusy = true;
      this.faceModelReviewTodoExportsError = "";
      try {
        const result = await this.api("/api/face-model/review-todo/exports?limit=5");
        this.faceModelReviewTodoExports = result.exports || [];
        if (showToast) {
          this.toast(this.faceModelReviewTodoExportSummary || "No review todo snapshots", this.faceModelReviewTodoExports.length ? "info" : "warning");
        }
      } catch (error) {
        this.faceModelReviewTodoExports = [];
        this.faceModelReviewTodoExportsError = `Review todo snapshots read failed: ${String(error).slice(0, 180)}`;
        if (showToast) {
          this.toast(String(error), "error");
        }
      } finally {
        this.reviewTodoExportsBusy = false;
      }
    },
    async loadFaceModelReviewProgress(showToast = false) {
      this.reviewProgressBusy = true;
      this.faceModelReviewProgressError = "";
      try {
        this.faceModelReviewProgress = await this.api("/api/face-model/review-progress?confusion_limit=5&snapshot_limit=5");
        if (showToast && this.faceModelReviewProgressLine) {
          this.toast(this.faceModelReviewProgressLine, "info");
        }
      } catch (error) {
        this.faceModelReviewProgress = null;
        this.faceModelReviewProgressError = `Review progress read failed: ${String(error).slice(0, 180)}`;
        if (showToast) {
          this.toast(String(error), "error");
        }
      } finally {
        this.reviewProgressBusy = false;
      }
    },
    attachFaceModelConfusionReviewConsistency(result) {
      if (!result || typeof result !== "object") {
        return;
      }
      const attach = (target) => (target && typeof target === "object" ? { ...target, confusion_review_consistency: result } : target);
      this.faceModelQualityPlan = attach(this.faceModelQualityPlan);
      this.faceModelRepairQueue = attach(this.faceModelRepairQueue);
      this.faceModelReviewTodo = attach(this.faceModelReviewTodo);
      this.faceModelReviewProgress = attach(this.faceModelReviewProgress);
    },
    async loadFaceModelConfusionReviewConsistency(showToast = false) {
      try {
        const result = await this.api("/api/face-model/confusions/reviews/consistency");
        this.attachFaceModelConfusionReviewConsistency(result);
        if (showToast) {
          const conflicts = Number(result.consistency_conflict_count || 0);
          const message = conflicts
            ? `Review graph has ${this.formatNumber(conflicts)} consistency conflict(s).`
            : "Review graph consistency is OK.";
          this.toast(message, conflicts ? "warning" : "success");
        }
        return result;
      } catch (error) {
        if (showToast) {
          this.toast(String(error), "error");
        }
        throw error;
      }
    },
    async loadFaceModelReviewProgressExports(showToast = false) {
      this.reviewProgressExportsBusy = true;
      this.faceModelReviewProgressExportsError = "";
      try {
        const result = await this.api("/api/face-model/review-progress/exports?limit=5");
        this.faceModelReviewProgressExports = result.exports || [];
        if (showToast) {
          this.toast(this.faceModelReviewProgressExportSummary || "No review progress snapshots", this.faceModelReviewProgressExports.length ? "info" : "warning");
        }
      } catch (error) {
        this.faceModelReviewProgressExports = [];
        this.faceModelReviewProgressExportsError = `Review progress snapshots read failed: ${String(error).slice(0, 180)}`;
        if (showToast) {
          this.toast(String(error), "error");
        }
      } finally {
        this.reviewProgressExportsBusy = false;
      }
    },
    async loadFaceModelConfusionReportExports(showToast = false) {
      this.confusionReportExportsBusy = true;
      this.faceModelConfusionReportExportsError = "";
      try {
        const result = await this.api("/api/face-model/confusions/exports?limit=5");
        this.faceModelConfusionReportExports = result.exports || [];
        if (showToast) {
          this.toast(this.faceModelConfusionReportExportSummary || "No review packs", this.faceModelConfusionReportExports.length ? "info" : "warning");
        }
      } catch (error) {
        this.faceModelConfusionReportExports = [];
        this.faceModelConfusionReportExportsError = `Review packs read failed: ${String(error).slice(0, 180)}`;
        if (showToast) {
          this.toast(String(error), "error");
        }
      } finally {
        this.confusionReportExportsBusy = false;
      }
    },
    async loadFaceModelConfusionDecisionExports(showToast = false) {
      this.confusionDecisionExportsBusy = true;
      this.faceModelConfusionDecisionExportsError = "";
      try {
        const result = await this.api("/api/face-model/confusions/decisions/exports?limit=5");
        this.faceModelConfusionDecisionExports = result.exports || [];
        this.faceModelConfusionDecisionApplyCandidate = result.recommended_apply_candidate || null;
        if (showToast) {
          this.toast(this.faceModelConfusionDecisionExportSummary || "No decision files", this.faceModelConfusionDecisionExports.length ? "info" : "warning");
        }
      } catch (error) {
        this.faceModelConfusionDecisionExports = [];
        this.faceModelConfusionDecisionApplyCandidate = null;
        this.faceModelConfusionDecisionExportsError = `Decision files read failed: ${String(error).slice(0, 180)}`;
        if (showToast) {
          this.toast(String(error), "error");
        }
      } finally {
        this.confusionDecisionExportsBusy = false;
      }
    },
    async loadFaceModelQualityPlanExports(showToast = false) {
      this.qualityPlanExportsBusy = true;
      this.faceModelQualityPlanExportsError = "";
      try {
        const result = await this.api("/api/face-model/quality-plan/exports?limit=6");
        this.faceModelQualityPlanExports = result.exports || [];
        if (showToast) {
          this.toast(this.faceModelQualityPlanExportSummary || "暂无质量计划快照", this.faceModelQualityPlanExports.length ? "info" : "warning");
        }
      } catch (error) {
        this.faceModelQualityPlanExports = [];
        this.faceModelQualityPlanExportsError = `质量计划快照读取失败：${String(error).slice(0, 180)}`;
        if (showToast) {
          this.toast(String(error), "error");
        }
      } finally {
        this.qualityPlanExportsBusy = false;
      }
    },
    async loadFaceModelRepairQueue(showToast = false) {
      this.faceModelRepairQueueBusy = true;
      this.faceModelRepairQueueError = "";
      try {
        this.faceModelRepairQueue = await this.api("/api/face-model/repair-queue?confusion_limit=5");
        if (showToast && this.faceModelRepairQueueSummary) {
          this.toast(this.faceModelRepairQueueSummary, "info");
        }
      } catch (error) {
        this.faceModelRepairQueue = null;
        this.faceModelRepairQueueError = `修复队列读取失败：${String(error).slice(0, 180)}`;
        if (showToast) {
          this.toast(String(error), "error");
        }
      } finally {
        this.faceModelRepairQueueBusy = false;
      }
    },
    async loadFaceModelConfusions() {
      if (!this.faceModel?.exists) {
        this.faceModelConfusions = null;
        return;
      }
      this.faceModelConfusions = await this.api("/api/face-model/confusions?limit=12&min_similarity=0.82&samples_per_side=6");
    },
    normalizeFaceModelPrimaryAction(action, fallbackSource = "readiness") {
      if (!action || typeof action !== "object") {
        return null;
      }
      const code = String(action.code || action.action_code || "").trim();
      if (!code) {
        return null;
      }
      const labels = {
        review_alias_group: "复核",
        mark_same_person: "先标记",
        merge_group: "看合并",
        preview_merge: "预检",
        review_confusion_pair: "复核",
        review_confusions: "复核",
        restore_baseline: "恢复基线",
        review_comparison: "看比较",
        export_index: this.faceModelActionText,
        improve_training_samples: "改进样本",
        run_evaluation: "评估",
        rerun_evaluation: "评估",
        run_calibration: "校准",
        rerun_calibration: "校准",
        train_classifier: "训练分类器",
      };
      const title = action.title || action.action_label || labels[code] || code;
      return {
        ...action,
        source: action.source || fallbackSource,
        code,
        action_code: code,
        title,
        action_label: action.action_label || title,
        label: action.label || labels[code] || title || "处理",
      };
    },
    faceModelPrimaryActionLine(action) {
      const title = action?.action_label || action?.title || action?.label || action?.code || "处理";
      const pieces = [];
      if (action?.target_name) {
        pieces.push(`目标 ${action.target_name}`);
      } else if (action?.canonical) {
        pieces.push(`目标 ${action.canonical}`);
      }
      if (Number(action?.pending_pair_count || 0) > 0) {
        const pendingText = `${this.formatNumber(action.pending_pair_count)} 个待处理 pair`;
        if (!String(title).includes(pendingText)) {
          pieces.push(pendingText);
        }
      }
      if (action?.detail) {
        pieces.push(action.detail);
      }
      if (action?.will_create_backup) {
        pieces.push("写库前会备份");
      } else if (action?.will_write_database) {
        pieces.push("会写库");
      }
      if (action?.original_media_untouched) {
        pieces.push("不碰原始媒体");
      }
      return `下一步 ${title}${pieces.length ? " · " + pieces.join(" · ") : ""}`;
    },
    async handleFaceModelReadinessAction() {
      const action = this.faceModelReadinessPrimaryAction;
      if (!action) {
        return;
      }
      const code = action.code || action.action_code || "";
      if (action.source === "repair_queue" && ["review_alias_group", "mark_same_person", "merge_group", "preview_merge"].includes(code)) {
        if (action.target_cluster_id) {
          await this.openFaceModelConfusionDialog({ clusterId: action.target_cluster_id, resetFilters: true });
          this.toast(action.action_label || action.title || "已打开复核入口", "info");
          return;
        }
        await this.openQualityPlanNextConfusion();
        return;
      }
      if (code === "review_confusion_pair") {
        await this.openQualityPlanNextConfusion();
      } else if (code === "review_confusions") {
        await this.openQualityPlanNextConfusion();
      } else if (code === "validate_confusion_reviews" || code === "resolve_confusion_review_consistency") {
        await this.loadFaceModelConfusionReviewConsistency(true);
      } else if (code === "restore_baseline") {
        const targetVersion = action.target_model_version || this.evaluationComparisonBaselineVersion;
        if (!targetVersion) {
          this.toast("比较报告里没有可恢复的基线版本", "warning");
          return;
        }
        this.restoreModelVersion = targetVersion;
        await this.loadSelectedFaceModelVersionDetail(targetVersion);
        await this.restoreFaceModelVersion();
      } else if (code === "review_comparison") {
        await this.loadEvaluationComparisons({ latest: true });
        this.toast(this.evaluationComparison ? "已载入最近评估比较" : "暂无评估比较报告", this.evaluationComparison ? "info" : "warning");
      } else if (code === "export_index") {
        await this.startFaceModelExportTask();
      } else if (code === "improve_training_samples") {
        this.toast(action.detail || "当前没有待复核混淆；请补充样本或清理标签后重新评估。", "info");
      } else if (code === "run_evaluation" || code === "rerun_evaluation") {
        await this.startEvaluationReport();
      } else if (code === "run_calibration" || code === "rerun_calibration") {
        await this.startCalibrationReport();
      } else if (code === "train_classifier") {
        await this.exportLightweightClassifier();
      }
    },
    async handleFaceModelQualityPlanAction(action) {
      const code = action?.code || "";
      if (!code) {
        return;
      }
      if (code === "review_confusions") {
        await this.openQualityPlanNextConfusion();
      } else if (code === "validate_confusion_reviews" || code === "resolve_confusion_review_consistency") {
        await this.loadFaceModelConfusionReviewConsistency(true);
      } else if (code === "strict_holdout_source") {
        await this.applyRepairTrainingPreflight(action);
      } else if (code === "export_index") {
        await this.startFaceModelExportTask();
      } else if (code === "improve_training_samples") {
        this.toast(action.detail || "当前没有待复核混淆；请补充样本或清理标签后重新评估。", "info");
      } else if (code === "run_evaluation" || code === "rerun_evaluation") {
        await this.startEvaluationReport();
      } else if (code === "run_calibration" || code === "rerun_calibration") {
        await this.startCalibrationReport();
      } else if (code === "train_classifier") {
        await this.exportLightweightClassifier();
      } else if (code === "review_comparison") {
        await this.loadEvaluationComparisons({ latest: true });
        this.toast(this.evaluationComparison ? "已载入最近评估比较" : "暂无评估比较报告", this.evaluationComparison ? "info" : "warning");
      } else if (code === "hold_calibration") {
        this.toast("当前校准质量门不安全，先复核混淆人物并重新评估。", "warning");
      } else {
        this.toast(action.detail || "该计划项需要人工处理。", "info");
      }
    },
    async handleFaceModelRepairQueueAction(item) {
      const code = item?.action_code || item?.code || "";
      if (!code) {
        return;
      }
      await this.handleFaceModelQualityPlanAction({ ...item, code, label: item?.action_label || item?.title });
    },
    async openQualityPlanNextConfusion() {
      const item = this.faceModelQualityPlan?.confusion_review?.next_item;
      if (!item) {
        await this.openFaceModelConfusionDialog({ resetFilters: true });
        return;
      }
      const clusterId = item?.left?.cluster_id;
      if (clusterId) {
        this.currentClusterId = String(clusterId);
        this.saveState();
      }
      await this.openFaceModelConfusionDialog({ item, targetKey: this.faceModelConfusionPairKey(item), resetFilters: true });
      const left = item.left?.name || `#${item.left?.cluster_id || "-"}`;
      const right = item.right?.name || `#${item.right?.cluster_id || "-"}`;
      this.toast(`已定位下一组：${left} ↔ ${right}`, "info");
    },
    async openFaceModelReviewTodo() {
      const url = this.faceModelReviewTodoReviewUrl;
      if (url) {
        try {
          const parsed = new URL(url, window.location.origin);
          const params = new URLSearchParams(parsed.search || "");
          const cluster = (params.get("cluster") || params.get("person") || "").trim();
          const quality = (params.get("quality") || "all").trim();
          const open = (params.get("open") || "").trim();
          if (open === "confusions") {
            await this.openFaceModelConfusionDialog({ clusterId: cluster || this.currentClusterId, resetFilters: true });
            return;
          }
          if (cluster) {
            await this.selectCluster(cluster, quality || "all");
            return;
          }
        } catch (error) {
          console.warn("Could not parse review todo URL", error);
        }
      }
      const next = this.faceModelReviewTodo?.next_review || {};
      const cluster = next.target_cluster_id || next.cluster_id || next.next_pair?.left_cluster_id || next.pair?.left_cluster_id;
      if (cluster) {
        await this.openFaceModelConfusionDialog({ clusterId: cluster, resetFilters: true });
        return;
      }
      await this.openQualityPlanNextConfusion();
    },
    async jumpToNextFaceModelConfusion() {
      if (!this.faceModelConfusionItems.length) {
        await this.loadFaceModelConfusions();
      }
      const visibleUnreviewed = this.faceModelConfusionFilteredItems.filter((item) => !this.hasFaceModelConfusionReview(item));
      const allUnreviewed = this.faceModelConfusionItems.filter((item) => !this.hasFaceModelConfusionReview(item));
      const pool = visibleUnreviewed.length ? visibleUnreviewed : allUnreviewed;
      if (!pool.length) {
        this.toast("当前混淆复核已处理完，可以更新索引并重新评估。", "success");
        return;
      }
      if (!visibleUnreviewed.length) {
        this.faceModelConfusionFilter = "unreviewed";
        this.faceModelConfusionSuggestionFilter = "all";
      }
      const currentKey = this.faceModelTargetConfusionKey || "";
      const currentIndex = pool.findIndex((item) => this.faceModelConfusionPairKey(item) === currentKey);
      const item = pool[(currentIndex + 1 + pool.length) % pool.length] || pool[0];
      const key = this.faceModelConfusionPairKey(item);
      if (item?.left?.cluster_id) {
        this.currentClusterId = String(item.left.cluster_id);
        this.saveState();
      }
      this.setFaceModelTargetConfusionKey(key);
      await nextTick();
      window.setTimeout(() => this.scrollFaceModelTargetConfusionIntoView(), 80);
      const left = item.left?.name || `#${item.left?.cluster_id || "-"}`;
      const right = item.right?.name || `#${item.right?.cluster_id || "-"}`;
      this.toast(`已定位：${left} ↔ ${right}`, "info");
    },
    faceModelConfusionPairKey(item) {
      const left = Number(item?.left?.cluster_id);
      const right = Number(item?.right?.cluster_id);
      if (!Number.isFinite(left) || !Number.isFinite(right) || left <= 0 || right <= 0) {
        return "";
      }
      return [left, right].sort((a, b) => a - b).join("-");
    },
    faceModelConfusionIncludesCluster(item, clusterId) {
      const target = Number(clusterId);
      if (!Number.isFinite(target) || target <= 0) {
        return false;
      }
      return Number(item?.left?.cluster_id) === target || Number(item?.right?.cluster_id) === target;
    },
    faceModelConfusionItemClass(item) {
      const key = this.faceModelConfusionPairKey(item);
      return {
        target: Boolean(key && key === this.faceModelTargetConfusionKey),
      };
    },
    setFaceModelTargetConfusionKey(key) {
      this.faceModelTargetConfusionKey = String(key || "");
    },
    setFaceModelTargetConfusionFromPlan() {
      const item = this.faceModelQualityPlan?.confusion_review?.next_item;
      const key = this.faceModelConfusionPairKey(item);
      this.setFaceModelTargetConfusionKey(key);
      return key;
    },
    scrollFaceModelTargetConfusionIntoView() {
      if (!this.faceModelTargetConfusionKey) {
        return;
      }
      const selector = `.confusion-list [data-confusion-key="${this.faceModelTargetConfusionKey}"]`;
      const element = document.querySelector(selector);
      if (element?.scrollIntoView) {
        element.scrollIntoView({ behavior: "smooth", block: "center" });
      }
    },
    faceModelRepairPlanActionLabel(item) {
      const code = item?.code || "";
      if (code === "review_confusions") return "复核混淆";
      if (code === "export_index") return "更新索引";
      if (code === "improve_training_samples") return "改进样本";
      if (code === "strict_holdout_source") return "应用预检";
      if (code === "run_evaluation") return "生成评估";
      if (code === "run_calibration") return "生成校准";
      return "";
    },
    faceModelRepairPlanActionType(item) {
      const code = item?.code || "";
      if (code === "strict_holdout_source") return "primary";
      if (item?.state === "current") return "warning";
      return "";
    },
    async handleFaceModelRepairPlanAction(item) {
      const code = item?.code || "";
      if (code === "review_confusions") {
        await this.openQualityPlanNextConfusion();
      } else if (code === "export_index") {
        await this.startFaceModelExportTask();
      } else if (code === "improve_training_samples") {
        this.toast(item.detail || "当前没有待复核混淆；请补充样本或清理标签后重新评估。", "info");
      } else if (code === "strict_holdout_source") {
        await this.applyRepairTrainingPreflight(item);
      } else if (code === "run_evaluation") {
        await this.startEvaluationReport();
      } else if (code === "run_calibration") {
        await this.startCalibrationReport();
      }
    },
    async applyRepairTrainingPreflight(item) {
      const root = String(this.trainingRoot || "").trim();
      const holdout = String(this.holdoutManifest || "").trim();
      if (!root) {
        this.toast("请先手动选择训练目录", "warning");
        return;
      }
      this.trainingRoot = root;
      if (holdout) {
        this.holdoutManifest = holdout;
      }
      await nextTick();
      this.scrollRepairTargetIntoView("trainingControl");
      await this.loadTrainingPreflight(true);
    },
    scrollRepairTargetIntoView(refName) {
      const target = this.$refs?.[refName];
      const element = Array.isArray(target) ? target[0] : target;
      if (element?.scrollIntoView) {
        element.scrollIntoView({ behavior: "smooth", block: "center" });
      }
    },
    async openFaceModelConfusionDialog(options = {}) {
      if (options.resetFilters) {
        this.faceModelConfusionFilter = "unreviewed";
        this.faceModelConfusionSuggestionFilter = "all";
      }
      await this.loadFaceModelConfusions();
      if (!this.faceModelConfusionItems.length) {
        this.setFaceModelTargetConfusionKey("");
        this.toast("当前没有需要复核的易混淆人物", "success");
        return;
      }
      let targetItem = options.item || null;
      let targetKey = String(options.targetKey || "");
      if (!targetKey && targetItem) {
        targetKey = this.faceModelConfusionPairKey(targetItem);
      }
      if (!targetKey && this.faceModelTargetConfusionKey) {
        targetKey = this.faceModelTargetConfusionKey;
      }
      if (!targetKey && options.clusterId) {
        const clusterId = Number(options.clusterId);
        targetItem = this.faceModelConfusionItems.find((item) => this.faceModelConfusionIncludesCluster(item, clusterId) && !this.hasFaceModelConfusionReview(item))
          || this.faceModelConfusionItems.find((item) => this.faceModelConfusionIncludesCluster(item, clusterId))
          || null;
        targetKey = this.faceModelConfusionPairKey(targetItem);
      }
      if (targetKey) {
        const storedTarget = targetItem || this.faceModelConfusionItems.find((item) => this.faceModelConfusionPairKey(item) === targetKey);
        const targetVisible = this.faceModelConfusionFilteredItems.some((item) => this.faceModelConfusionPairKey(item) === targetKey);
        if (storedTarget && !targetVisible) {
          const decision = this.faceModelConfusionReviewDecision(storedTarget);
          this.faceModelConfusionFilter = decision || "unreviewed";
          this.faceModelConfusionSuggestionFilter = "all";
        }
        if (storedTarget && this.hasFaceModelConfusionReview(storedTarget) && this.faceModelConfusionFilter === "unreviewed") {
          this.faceModelConfusionFilter = this.faceModelConfusionReviewDecision(storedTarget) || "reviewed";
        }
        this.setFaceModelTargetConfusionKey(targetKey);
      }
      this.faceModelConfusionDialogVisible = true;
      await nextTick();
      window.setTimeout(() => this.scrollFaceModelTargetConfusionIntoView(), 80);
    },
    async exportFaceModelConfusionReport(targetCurrent = false) {
      this.confusionReportBusy = true;
      try {
        const body = {
          limit: 24,
          min_similarity: 0.82,
          samples_per_side: 8,
          base_url: window.location.origin,
        };
        if (targetCurrent && this.numericCurrentClusterId) {
          body.target_cluster_id = this.numericCurrentClusterId;
        }
        const result = await this.api("/api/face-model/confusions/export", {
          method: "POST",
          body: JSON.stringify(body),
        });
        const path = result.html_path || result.html_url || "exports/confusion_review.html";
        const target = result.target_filter?.requested ? ` · 聚焦 ${result.target_filter.after_count || 0}/${result.target_filter.before_count || 0}` : "";
        this.toast(`已生成复核包：${path}${target}`, "success");
        await this.loadFaceModelConfusionReportExports(false);
        if (result.html_url) {
          window.open(result.html_url, "_blank", "noopener");
        }
      } catch (error) {
        this.toast(String(error), "error");
      } finally {
        this.confusionReportBusy = false;
      }
    },
    async exportFaceModelNextReviewPack() {
      this.nextReviewPackBusy = true;
      try {
        const result = await this.api("/api/face-model/confusions/export-next-review", {
          method: "POST",
          body: JSON.stringify({
            confusion_limit: 8,
            limit: 24,
            min_similarity: 0.82,
            samples_per_side: 8,
            base_url: window.location.origin,
          }),
        });
        if (!result.ok) {
          this.toast(result.reason || "没有可导出的下一复核目标", "warning");
          return;
        }
        const target = result.target?.target_name || result.target?.target_cluster_id || "下一复核目标";
        const path = result.html_path || result.html_url || "exports/confusion_review.html";
        const focus = result.target_filter?.requested ? ` · ${result.target_filter.after_count || 0}/${result.target_filter.before_count || 0}` : "";
        this.toast(`已生成${target}复核包：${path}${focus}`, "success");
        await this.loadFaceModelConfusionReportExports(false);
        if (result.html_url) {
          window.open(result.html_url, "_blank", "noopener");
        }
      } catch (error) {
        this.toast(String(error), "error");
      } finally {
        this.nextReviewPackBusy = false;
      }
    },
    async exportFaceModelNextReviewKit(prefill = "none") {
      this.nextReviewKitBusy = true;
      try {
        const prefillMode = prefill === "same-canonical" ? "same-canonical" : "none";
        const result = await this.api("/api/face-model/confusions/export-next-review-kit", {
          method: "POST",
          body: JSON.stringify({
            confusion_limit: 8,
            limit: 24,
            min_similarity: 0.82,
            samples_per_side: 8,
            base_url: window.location.origin,
            prefill: prefillMode,
          }),
        });
        if (!result.ok) {
          this.toast(result.reason || "No next review target for a decision kit", "warning");
          return;
        }
        const target = result.target?.target_name || result.target?.target_cluster_id || "next review target";
        const localFiles = result.local_files || {};
        const editor = result.decision_html_url || result.decision_json_url || localFiles.decision_html || localFiles.decision_json || result.decision_template?.html_path || result.decision_template?.json_path || "";
        const prefillInfo = result.decision_template?.prefill;
        const prefillLine = prefillInfo?.mode && prefillInfo.mode !== "none" ? ` / prefilled ${prefillInfo.prefilled_count || 0}` : "";
        const dryRun = result.decision_dry_run;
        const dryRunLine = dryRun ? ` / dry-run ${dryRun.applyable_count || 0} applyable, ${dryRun.invalid_count || 0} invalid, ${dryRun.consistency_conflict_count || 0} conflicts` : "";
        const impact = dryRun?.apply_impact;
        const impactLine = impact ? ` / impact +${impact.would_create_count || 0} create, ${impact.would_update_count || 0} update` : "";
        const coverage = impact?.target_coverage;
        const coverageLine = coverage?.target_pair_count ? ` / target ${coverage.applyable_target_pair_count || 0}/${coverage.target_pair_count}` : "";
        const sourceIntegrity = dryRun?.source_pack_integrity;
        const sourceLine = sourceIntegrity?.status ? ` / source ${sourceIntegrity.ok ? sourceIntegrity.status : "pack issue"}` : "";
        const confirmationLine = dryRun?.requires_confirmation ? " / review confirmation required before apply" : "";
        this.toast(`Decision kit created for ${target}${prefillLine}${dryRunLine}${impactLine}${coverageLine}${sourceLine}${confirmationLine}: ${editor || "exports"}`, dryRun && (!dryRun.ok || dryRun.requires_confirmation) ? "warning" : "success");
        await this.loadFaceModelConfusionReportExports(false);
        await this.loadFaceModelConfusionDecisionExports(false);
        if (editor) {
          window.open(editor, "_blank", "noopener");
        }
      } catch (error) {
        this.toast(String(error), "error");
      } finally {
        this.nextReviewKitBusy = false;
      }
    },
    async createFaceModelConfusionDecisionTemplate(item) {
      if (!item?.name) {
        this.toast("Review pack file is missing", "warning");
        return;
      }
      this.confusionDecisionTemplateBusy = true;
      try {
        const result = await this.api("/api/face-model/confusions/decisions/template", {
          method: "POST",
          body: JSON.stringify({ pack_name: item.name }),
        });
        const path = result.html_path || result.json_path || result.html_url || result.json_url || "exports/confusion_decisions.html";
        this.toast(`Decision editor created: ${path}`, "success");
        await this.loadFaceModelConfusionDecisionExports(false);
        if (result.html_url || result.json_url) {
          window.open(result.html_url || result.json_url, "_blank", "noopener");
        }
      } catch (error) {
        this.toast(String(error), "error");
      } finally {
        this.confusionDecisionTemplateBusy = false;
      }
    },
    confusionDecisionExportName(item) {
      return item?.json_name || item?.name || "";
    },
    async previewFaceModelConfusionDecisionApply(item) {
      await this.applyFaceModelConfusionDecisionExport(item, { dryRun: true });
    },
    async applyFaceModelConfusionDecisionExport(item, { dryRun = false } = {}) {
      const decisionName = this.confusionDecisionExportName(item);
      if (!decisionName) {
        this.toast("Decision file is missing", "warning");
        return;
      }
      if (!dryRun && item?.apply_blocked) {
        this.toast("This decision file is blocked by dry-run checks.", "warning");
        return;
      }
      if (!dryRun) {
        const detail = this.faceModelConfusionDecisionExportLine(item);
        const message = [
          "Apply reviewed confusion decisions?",
          "",
          decisionName,
          detail,
          "",
          "This writes local face_confusion_review rows and creates a SQLite backup first.",
          "It will not move, delete, rename, or send original photos/videos anywhere.",
          "Continue only after you manually reviewed the HTML/JSON evidence.",
        ].join("\n");
        if (!window.confirm(message)) {
          return;
        }
      }
      this.confusionDecisionApplyBusy = true;
      this.faceModelConfusionDecisionApplyError = "";
      try {
        const result = await this.api("/api/face-model/confusions/decisions/apply", {
          method: "POST",
          body: JSON.stringify({
            decision_name: decisionName,
            dry_run: dryRun,
            confirm_reviewed: !dryRun,
          }),
        });
        if (dryRun) {
          this.faceModelConfusionDecisionApplyPreview = result;
          const impact = result.apply_impact || {};
          this.toast(`Dry run OK: ${this.formatNumber(result.applyable_count || 0)} applyable, +${this.formatNumber(impact.would_create_count || 0)} create, ${this.formatNumber(impact.would_update_count || 0)} update`, result.ok ? "success" : "warning");
          return;
        }
        this.faceModelConfusionDecisionApplyPreview = null;
        this.faceModelReviewDirty = true;
        const applied = Number(result.applied_count || 0);
        const backup = result.backup ? ` Backup: ${result.backup}` : "";
        this.toast(`Applied ${this.formatNumber(applied)} reviewed decision(s).${backup}`, "success");
        await Promise.allSettled([
          this.loadFaceModelConfusionReviewConsistency(false),
          this.loadFaceModelQualityPlan(false),
          this.loadFaceModelRepairQueue(false),
          this.loadFaceModelReviewProgress(false),
          this.loadFaceModelConfusionDecisionExports(false),
          this.loadFaceModelReadiness(false),
          this.loadFaceModelClassificationGate(false),
        ]);
      } catch (error) {
        this.faceModelConfusionDecisionApplyError = `Decision apply failed: ${String(error).slice(0, 180)}`;
        this.toast(String(error), "error");
      } finally {
        this.confusionDecisionApplyBusy = false;
      }
    },
    async exportFaceModelQualityPlan() {
      this.qualityPlanExportBusy = true;
      try {
        const result = await this.api("/api/face-model/quality-plan/export", {
          method: "POST",
          body: JSON.stringify({
            confusion_limit: 12,
            include_readiness: false,
          }),
        });
        const path = result.markdown_path || result.json_path || "exports/quality_plan.md";
        this.toast(`已导出质量计划：${path}`, "success");
        await this.loadFaceModelQualityPlanExports();
        if (result.markdown_url) {
          window.open(result.markdown_url, "_blank", "noopener");
        }
      } catch (error) {
        this.toast(String(error), "error");
      } finally {
        this.qualityPlanExportBusy = false;
      }
    },
    async exportFaceModelRepairQueue() {
      this.repairQueueExportBusy = true;
      try {
        const result = await this.api("/api/face-model/repair-queue/export", {
          method: "POST",
          body: JSON.stringify({
            confusion_limit: 12,
          }),
        });
        const path = result.markdown_path || result.json_path || "exports/repair_queue.md";
        this.toast(`已导出修复队列：${path}`, "success");
        if (result.markdown_url) {
          window.open(result.markdown_url, "_blank", "noopener");
        }
      } catch (error) {
        this.toast(String(error), "error");
      } finally {
        this.repairQueueExportBusy = false;
      }
    },
    async exportFaceModelReviewTodo() {
      this.reviewTodoExportBusy = true;
      try {
        const result = await this.api("/api/face-model/review-todo/export", {
          method: "POST",
          body: JSON.stringify({
            confusion_limit: 12,
          }),
        });
        const path = result.markdown_path || result.json_path || "exports/review_todo.md";
        this.toast(`Review todo exported: ${path}`, "success");
        await this.loadFaceModelReviewTodoExports();
        if (result.markdown_url) {
          window.open(result.markdown_url, "_blank", "noopener");
        }
      } catch (error) {
        this.toast(String(error), "error");
      } finally {
        this.reviewTodoExportBusy = false;
      }
    },
    async exportFaceModelReviewProgress() {
      this.reviewProgressExportBusy = true;
      try {
        const result = await this.api("/api/face-model/review-progress/export", {
          method: "POST",
          body: JSON.stringify({
            confusion_limit: 12,
            snapshot_limit: 5,
          }),
        });
        const path = result.markdown_path || result.json_path || "exports/review_progress.md";
        this.toast(`Review progress exported: ${path}`, "success");
        await this.loadFaceModelReviewProgressExports();
        if (result.markdown_url) {
          window.open(result.markdown_url, "_blank", "noopener");
        }
      } catch (error) {
        this.toast(String(error), "error");
      } finally {
        this.reviewProgressExportBusy = false;
      }
    },
    async previewFaceModelRepairQueuePrimaryAction() {
      if (this.repairQueuePrimaryPreviewBusy) {
        return;
      }
      this.repairQueuePrimaryPreviewBusy = true;
      try {
        const result = await this.api("/api/face-model/repair-queue/primary-action/preview?confusion_limit=8");
        const lines = Array.isArray(result.preview_lines) ? result.preview_lines.filter(Boolean) : [];
        const summary = lines.slice(0, 5).join("；") || "当前没有可预检的修复动作";
        const execution = result.execution || {};
        const suffix = execution.can_execute ? "" : "；当前动作还不能直接执行";
        this.faceModelReviewLastAction = `修复队列预检：${summary}${suffix}`;
        storage.set("fam.faceModelReviewLastAction", this.faceModelReviewLastAction);
        this.toast(`${summary}${suffix}`, result.will_write_database ? "warning" : "info");
      } catch (error) {
        this.toast(String(error), "error");
      } finally {
        this.repairQueuePrimaryPreviewBusy = false;
      }
    },
    async runFaceModelRepairQueuePrimaryAction() {
      if (this.faceModelRepairQueuePrimaryRunDisabled) {
        return;
      }
      const action = this.faceModelRepairQueue?.primary_action || {};
      const code = action.action_code || "";
      const group = this.faceModelRepairQueuePrimaryAliasGroup;
      this.repairQueuePrimaryActionBusy = true;
      try {
        if (code === "mark_same_person" && group) {
          await this.reviewFaceModelAliasGroup(group);
        } else if (code === "merge_group" && group) {
          await this.mergeFaceModelAliasGroup(group);
        } else if (code === "preview_merge" && group) {
          await this.previewFaceModelAliasGroupMerge(group);
        } else if (code === "review_alias_group" && group?.target_cluster_id) {
          await this.openFaceModelConfusionDialog({ clusterId: group.target_cluster_id, resetFilters: true });
        } else if (code === "review_confusion_pair" || code === "review_confusions") {
          await this.openQualityPlanNextConfusion();
        } else if (code === "validate_confusion_reviews") {
          await this.loadFaceModelConfusionReviewConsistency(true);
        } else {
          this.toast(action.action_label || "当前修复动作需要人工处理。", "info");
        }
      } finally {
        this.repairQueuePrimaryActionBusy = false;
      }
    },
    openQualityPlanExport(item) {
      const url = item?.markdown_url || item?.html_url || item?.json_url;
      if (url) {
        window.open(url, "_blank", "noopener");
      }
    },
    confusionRiskLabel(risk) {
      const labels = { high: "高", medium: "中", low: "低" };
      return labels[risk] || "待";
    },
    confusionSideMeta(side) {
      if (!side) {
        return "-";
      }
      const stats = [
        `${this.formatNumber(side.face_count || 0)} 人脸`,
        `${this.formatNumber(side.image_count || 0)} 照片`,
        `${this.formatNumber(side.video_count || 0)} 视频`,
      ];
      if (side.prototype_sample_count != null) {
        stats.push(`${this.formatNumber(side.prototype_sample_count)} 样本`);
      }
      return stats.join(" · ");
    },
    confusionSuggestionLines(item) {
      const suggestion = item?.suggestion || {};
      const lines = [];
      if (item?.review_priority?.label) {
        lines.push(item.review_priority.label);
      }
      if (suggestion.action_hint) {
        lines.push(suggestion.action_hint);
      }
      const reasons = Array.isArray(suggestion.reasons) ? suggestion.reasons : [];
      if (reasons.length) {
        lines.push(`证据：${reasons.join("；")}`);
      }
      const shared = Array.isArray(suggestion.shared_filenames) ? suggestion.shared_filenames : [];
      if (shared.length) {
        lines.push(`重合样本：${shared.slice(0, 3).join("、")}`);
      }
      return lines;
    },
    confusionSuggestionClass(item) {
      const tone = item?.suggestion?.tone || "neutral";
      return {
        merge: "merge",
        review: "review",
        neutral: "neutral",
      }[tone] || "neutral";
    },
    faceModelConfusionReviewDecision(item) {
      return item?.review?.decision || (item?.reviewed ? "distinct" : item?.reviewed_same_person ? "same_person" : "");
    },
    hasFaceModelConfusionReview(item) {
      return Boolean(this.faceModelConfusionReviewDecision(item));
    },
    isFaceModelConfusionReviewed(item) {
      return this.faceModelConfusionReviewDecision(item) === "distinct";
    },
    isFaceModelConfusionSamePerson(item) {
      return this.faceModelConfusionReviewDecision(item) === "same_person";
    },
    async markFaceModelConfusionDistinct(item) {
      await this.reviewFaceModelConfusion(item, "distinct");
    },
    async markFaceModelConfusionSamePerson(item) {
      await this.reviewFaceModelConfusion(item, "same_person");
    },
    aliasGroupReviewPairs(group) {
      const pairs = Array.isArray(group?.pairs) ? group.pairs : [];
      return pairs
        .map((pair) => ({
          left_cluster_id: Number(pair.left_cluster_id),
          right_cluster_id: Number(pair.right_cluster_id),
          similarity: pair.similarity ?? null,
          reason: pair.alias_basis || pair.risk || "alias_group_review",
          review_decision: pair.review_decision || "",
        }))
        .filter((pair) => (
          Number.isFinite(pair.left_cluster_id)
          && Number.isFinite(pair.right_cluster_id)
          && pair.left_cluster_id !== pair.right_cluster_id
          && !pair.review_decision
        ));
    },
    aliasGroupMergePairs(group) {
      const pairs = Array.isArray(group?.pairs) ? group.pairs : [];
      return pairs
        .map((pair) => ({
          left_cluster_id: Number(pair.left_cluster_id),
          right_cluster_id: Number(pair.right_cluster_id),
          similarity: pair.similarity ?? null,
          reason: pair.alias_basis || pair.risk || "alias_group_merge",
        }))
        .filter((pair) => Number.isFinite(pair.left_cluster_id) && Number.isFinite(pair.right_cluster_id) && pair.left_cluster_id !== pair.right_cluster_id);
    },
    aliasGroupMergePayload(group) {
      const plan = this.faceModelAliasGroupMergePlan(group);
      return {
        source_cluster_ids: plan.sourceIds,
        target_cluster_id: Number(plan.target?.clusterId || 0),
        model_version: this.faceModel?.model_version || this.faceModelReadiness?.model?.model_version || "",
        canonical: group?.canonical || "标签别名组",
        expected_queue_fingerprint: this.repairQueueFingerprintForAliasGroup(group, "merge_group") || undefined,
        pairs: this.aliasGroupMergePairs(group),
      };
    },
    repairQueueFingerprintForAliasGroup(group, actionCode) {
      const action = this.faceModelRepairQueue?.primary_action || {};
      if (!action.queue_fingerprint || action.action_code !== actionCode) {
        return "";
      }
      const primaryGroup = this.faceModelRepairQueuePrimaryAliasGroup;
      if (!primaryGroup || !group) {
        return "";
      }
      const primaryTarget = Number(primaryGroup.target_cluster_id || 0);
      const groupTarget = Number(group.target_cluster_id || 0);
      const primaryCanonical = String(primaryGroup.canonical || "").toLowerCase();
      const groupCanonical = String(group.canonical || "").toLowerCase();
      if ((primaryTarget && primaryTarget === groupTarget) || (primaryCanonical && primaryCanonical === groupCanonical)) {
        return action.queue_fingerprint;
      }
      return "";
    },
    aliasGroupMergePreviewText(result) {
      const sourceNames = Array.isArray(result?.source_names) ? result.source_names.filter(Boolean).join(" / ") : "";
      const movedFaces = this.formatNumber(Number(result?.moved_faces || 0));
      if (result?.ready) {
        const targetName = result.target_name || `#${result.target_cluster_id}`;
        return `预检通过：可合并 ${this.formatNumber(result.source_count || 0)} 个人物到「${targetName}」，预计移动 ${movedFaces} 张人脸。会先创建数据库备份，原始照片/视频不动。${sourceNames ? ` 来源：${sourceNames}` : ""}`;
      }
      const first = Array.isArray(result?.unready_pairs) && result.unready_pairs.length
        ? result.unready_pairs[0]
        : null;
      const firstPair = first ? `，例如「${first.left_name || first.left_cluster_id}」与「${first.right_name || first.right_cluster_id}」` : "";
      return `预检未通过：还有 ${this.formatNumber(result?.unready_pair_count || 0)} 组关系没有标记为同一人${firstPair}。请先点“标记同组”，再合并。`;
    },
    async previewFaceModelAliasGroupMerge(group) {
      if (this.aliasGroupMergePreviewBusy) {
        return;
      }
      const payload = this.aliasGroupMergePayload(group);
      if (!payload.target_cluster_id || !payload.source_cluster_ids.length || !payload.pairs.length) {
        this.toast("这一组还没有可预检的合并计划", "warning");
        return;
      }
      this.aliasGroupMergePreviewBusy = true;
      try {
        const result = await this.api("/api/face-model/confusions/merge-alias-group/preview", {
          method: "POST",
          body: JSON.stringify(payload),
        });
        const message = this.aliasGroupMergePreviewText(result);
        this.faceModelReviewLastAction = message;
        storage.set("fam.faceModelReviewLastAction", this.faceModelReviewLastAction);
        this.toast(message, result.ready ? "success" : "warning");
      } catch (error) {
        this.toast(String(error), "error");
      } finally {
        this.aliasGroupMergePreviewBusy = false;
      }
    },
    async reviewFaceModelAliasGroup(group) {
      const pairs = this.aliasGroupReviewPairs(group);
      if (!pairs.length || this.aliasGroupReviewBusy) {
        return;
      }
      const canonical = group?.canonical || "标签别名组";
      const members = this.faceModelAliasGroupMembers(group);
      if (!window.confirm(`确认将“${canonical}”这一组的 ${this.formatNumber(pairs.length)} 个待处理关系标记为同一人候选？\n\n${members}\n\n这只会写入复核记录并创建数据库备份，不会合并人物、移动照片或删除文件。后续仍需要人工合并人物并更新索引。`)) {
        return;
      }
      this.aliasGroupReviewBusy = true;
      try {
        const result = await this.api("/api/face-model/confusions/review-alias-group", {
          method: "POST",
          body: JSON.stringify({
            decision: "same_person",
            model_version: this.faceModel?.model_version || this.faceModelReadiness?.model?.model_version || "",
            canonical,
            note: `Alias group marked from UI: ${canonical}`,
            expected_queue_fingerprint: this.repairQueueFingerprintForAliasGroup(group, "mark_same_person") || undefined,
            pairs,
          }),
        });
        const count = Number(result.review_count || pairs.length || 0);
        this.toast(`已标记 ${this.formatNumber(count)} 组别名关系；请继续合并人物并更新索引。`, "success");
        this.faceModelReviewLastAction = `已标记标签别名组“${canonical}”，下一步合并人物并更新索引。`;
        storage.set("fam.faceModelReviewLastAction", this.faceModelReviewLastAction);
        await this.loadFaceModelReadiness();
        await this.loadFaceModelQualityPlan();
        await this.loadFaceModelRepairQueue();
        await this.loadFaceModelConfusions();
      } catch (error) {
        this.toast(String(error), "error");
      } finally {
        this.aliasGroupReviewBusy = false;
      }
    },
    async mergeFaceModelAliasGroup(group) {
      if (this.faceModelAliasGroupMergeDisabled(group)) {
        return;
      }
      const plan = this.faceModelAliasGroupMergePlan(group);
      const canonical = group?.canonical || "标签别名组";
      const sourceNames = plan.sourceNames.join(" / ");
      if (!window.confirm(`确认把“${canonical}”这一整组人物合并到「${plan.targetName}」？\n\n将合并：${sourceNames}\n预计移动人脸：${this.formatNumber(plan.movedFaceCount)}\n\n这会写入数据库并创建备份，可在最近操作里撤销；不会移动、删除或改名原始照片/视频。合并后需要更新私人特征索引并重新评估。`)) {
        return;
      }
      this.aliasGroupMergeBusy = true;
      try {
        const result = await this.api("/api/face-model/confusions/merge-alias-group", {
          method: "POST",
          body: JSON.stringify(this.aliasGroupMergePayload(group)),
        });
        this.faceModelReviewDirty = true;
        this.currentClusterId = String(plan.target.clusterId);
        this.faceModelReviewLastAction = `已将标签别名组“${canonical}”合并到「${plan.targetName}」，下一步更新索引并重新评估。`;
        this.toast(`已合并 ${this.formatNumber(plan.sourceCount)} 个人物，移动 ${this.formatNumber(result.moved_faces || plan.movedFaceCount)} 张人脸`, "success");
        await this.refreshAll();
        await this.loadFaceModelReadiness();
        await this.loadFaceModelQualityPlan();
        await this.loadFaceModelRepairQueue();
        await this.loadFaceModelConfusions();
        if (!this.faceModelConfusionItems.length) {
          this.faceModelConfusionDialogVisible = false;
        }
      } catch (error) {
        this.toast(String(error), "error");
      } finally {
        this.aliasGroupMergeBusy = false;
      }
    },
    async reviewFaceModelConfusion(item, decision) {
      const left = item?.left;
      const right = item?.right;
      if (!left?.cluster_id || !right?.cluster_id || Number(left.cluster_id) === Number(right.cluster_id)) {
        return;
      }
      const leftName = left.name || `人物 ${left.cluster_id}`;
      const rightName = right.name || `人物 ${right.cluster_id}`;
      const isSamePerson = decision === "same_person";
      const isPossibleLabelAlias = item?.suggestion?.code === "possible_label_alias";
      const isReportMisidentification = !isPossibleLabelAlias && (item?.source === "report" || item?.suggestion?.code === "reported_misidentification");
      const label = isSamePerson ? "同一人/重复人物" : "不同人";
      const followUp = isSamePerson
        ? "后续仍需要合并人物或重建索引。"
        : isPossibleLabelAlias
          ? "这会确认它不是标签别名；若此项来自评估报告，后续仍需要按真实误识别更新索引并重新评估。"
        : isReportMisidentification
          ? "这会确认当前评估里的误识别是真实问题；复核队列会收起此项，但仍需要更新索引并重新评估。"
          : "后续门禁不再把这组当作未处理高风险。";
      if (!window.confirm(`确认“${leftName}”和“${rightName}”是${label}？这会写入复核记录，${followUp}`)) {
        return;
      }
      await this.api("/api/face-model/confusions/review", {
        method: "POST",
        body: JSON.stringify({
          left_cluster_id: Number(left.cluster_id),
          right_cluster_id: Number(right.cluster_id),
          decision,
          model_version: this.faceModel?.model_version || this.faceModelReadiness?.model?.model_version || "",
          similarity: item.similarity ?? null,
          reason: item.reason || item.risk || "",
        }),
      });
      if (isSamePerson) {
        this.toast("已标记为同一人，建议继续合并人物并更新索引。", "success");
        this.faceModelReviewLastAction = "已记录同一人复核，下一步合并人物或更新索引。";
      } else if (isPossibleLabelAlias) {
        this.toast("已确认这不是标签别名；如果它来自评估报告，请继续按真实误识别处理。", "warning");
        this.faceModelReviewLastAction = "已否定标签别名假设；继续复核剩余风险，完成后更新索引并重新评估。";
      } else if (isReportMisidentification) {
        this.toast("已确认这是真实误识别；复核后需要更新索引并重新评估。", "warning");
        this.faceModelReviewLastAction = "已确认真实误识别，继续复核剩余报告风险；完成后更新索引并重新评估。";
      } else {
        this.toast("已确认这两个人不同，模型门禁会忽略这组已复核风险。", "success");
        this.faceModelReviewLastAction = "已记录不同人复核，继续处理剩余高风险混淆对。";
      }
      await this.loadFaceModelReadiness();
      await this.loadFaceModelQualityPlan();
      await this.loadFaceModelRepairQueue();
      await this.loadFaceModelConfusions();
      this.setFaceModelTargetConfusionFromPlan();
      await nextTick();
      window.setTimeout(() => this.scrollFaceModelTargetConfusionIntoView(), 80);
    },
    async clearFaceModelConfusionReview(item) {
      const left = item?.left;
      const right = item?.right;
      if (!left?.cluster_id || !right?.cluster_id || Number(left.cluster_id) === Number(right.cluster_id)) {
        return;
      }
      if (!this.hasFaceModelConfusionReview(item)) {
        return;
      }
      const leftName = left.name || `人物 ${left.cluster_id}`;
      const rightName = right.name || `人物 ${right.cluster_id}`;
      if (!window.confirm(`撤销“${leftName}”和“${rightName}”这条复核判断？\n\n这只会删除本地复核记录并创建数据库备份，不会移动、删除或改名原始照片/视频。撤销后这组会重新回到待复核队列。`)) {
        return;
      }
      const result = await this.api("/api/face-model/confusions/review/clear", {
        method: "POST",
        body: JSON.stringify({
          left_cluster_id: Number(left.cluster_id),
          right_cluster_id: Number(right.cluster_id),
          model_version: item.review?.model_version || this.faceModel?.model_version || this.faceModelReadiness?.model?.model_version || "",
        }),
      });
      if (result?.ok === false) {
        this.toast(result.message || "没有找到可撤销的复核判断", "warning");
      } else {
        this.toast("已撤销这条复核判断，已创建数据库备份。", "success");
      }
      this.faceModelReviewLastAction = `已撤销“${leftName}”和“${rightName}”的复核判断；请重新核对后再选择不同人或同一人。`;
      storage.set("fam.faceModelReviewLastAction", this.faceModelReviewLastAction);
      await this.loadFaceModelReadiness();
      await this.loadFaceModelQualityPlan();
      await this.loadFaceModelRepairQueue();
      await this.loadFaceModelConfusions();
      this.setFaceModelTargetConfusionFromPlan();
      await nextTick();
      window.setTimeout(() => this.scrollFaceModelTargetConfusionIntoView(), 80);
    },
    async selectFaceModelConfusionSide(side) {
      if (!side?.cluster_id) {
        return;
      }
      this.faceModelConfusionDialogVisible = false;
      await this.selectCluster(side.cluster_id, "all");
    },
    async mergeFaceModelConfusion(item, targetSideName) {
      const left = item?.left;
      const right = item?.right;
      const target = targetSideName === "left" ? left : right;
      const source = targetSideName === "left" ? right : left;
      if (!source?.cluster_id || !target?.cluster_id || Number(source.cluster_id) === Number(target.cluster_id)) {
        return;
      }
      const sourceName = source.name || `人物 ${source.cluster_id}`;
      const targetName = target.name || `人物 ${target.cluster_id}`;
      if (!window.confirm(`确认把「${sourceName}」合并到「${targetName}」？操作会写入数据库，并可在最近操作中撤销。`)) {
        return;
      }
      await this.api("/api/clusters/merge", {
        method: "POST",
        body: JSON.stringify({
          source_cluster_ids: [Number(source.cluster_id)],
          target_cluster_id: Number(target.cluster_id),
        }),
      });
      this.faceModelReviewDirty = true;
      this.faceModelReviewLastAction = `已合并「${sourceName}」到「${targetName}」，需要更新私人特征索引后再评估。`;
      this.toast("人物已合并，下一步更新特征索引并重新评估", "success");
      this.currentClusterId = String(target.cluster_id);
      await this.refreshAll();
      await this.loadFaceModelConfusions();
      if (!this.faceModelConfusionItems.length) {
        this.faceModelConfusionDialogVisible = false;
      }
    },
    async loadFaceModelVersions() {
      const result = await this.api("/api/face-model/versions");
      this.faceModelVersions = result.versions || [];
      const names = this.faceModelVersions.map((item) => item.model_version);
      if (this.restoreModelVersion && !names.includes(this.restoreModelVersion)) {
        this.restoreModelVersion = "";
      }
      if (this.evaluationModelVersion !== "current" && !names.includes(this.evaluationModelVersion)) {
        this.evaluationModelVersion = "current";
      }
      if (!this.restoreModelVersion) {
        const candidate = this.faceModelVersions.find((item) => item.model_version !== this.faceModel?.model_version);
        this.restoreModelVersion = candidate?.model_version || "";
      }
      await this.loadSelectedFaceModelVersionDetail();
    },
    async loadFaceModelEvents() {
      try {
        const result = await this.api("/api/face-model/version-timeline?limit=8");
        this.faceModelEvents = result.events || [];
      } catch {
        this.faceModelEvents = [];
      }
    },
    async loadSelectedFaceModelVersionDetail(modelVersion = this.restoreModelVersion) {
      const version = String(modelVersion || "").trim();
      if (!version) {
        this.faceModelVersionDetail = null;
        this.faceModelVersionLoading = false;
        return;
      }
      this.faceModelVersionLoading = true;
      try {
        const result = await this.api(`/api/face-model/versions/${encodeURIComponent(version)}`);
        if (this.restoreModelVersion === version) {
          this.faceModelVersionDetail = result.version || null;
        }
      } catch (error) {
        if (this.restoreModelVersion === version) {
          this.faceModelVersionDetail = { model_version: version, error: String(error) };
        }
      } finally {
        if (this.restoreModelVersion === version) {
          this.faceModelVersionLoading = false;
        }
      }
    },
    async loadClassifierVersions() {
      const result = await this.api("/api/face-model/classifier/versions");
      this.classifierVersions = result.versions || [];
      const names = this.classifierVersions.map((item) => item.classifier_version);
      if (this.restoreClassifierVersion && !names.includes(this.restoreClassifierVersion)) {
        this.restoreClassifierVersion = "";
      }
      if (!this.restoreClassifierVersion) {
        const current = this.faceModel?.classifier?.classifier_version || "";
        const candidate = this.classifierVersions.find((item) => item.classifier_version !== current) || this.classifierVersions[0];
        this.restoreClassifierVersion = candidate?.classifier_version || "";
      }
      await this.loadSelectedClassifierVersionDetail();
    },
    async loadClassifierEvents() {
      try {
        const result = await this.api("/api/face-model/classifier/version-timeline?limit=6");
        this.classifierEvents = result.events || [];
      } catch {
        this.classifierEvents = [];
      }
    },
    async loadSelectedClassifierVersionDetail(classifierVersion = this.restoreClassifierVersion) {
      const version = String(classifierVersion || "").trim();
      if (!version) {
        this.classifierVersionDetail = null;
        this.classifierVersionLoading = false;
        return;
      }
      this.classifierVersionLoading = true;
      try {
        const result = await this.api(`/api/face-model/classifier/versions/${encodeURIComponent(version)}`);
        if (this.restoreClassifierVersion === version) {
          this.classifierVersionDetail = result.version || null;
        }
      } catch (error) {
        if (this.restoreClassifierVersion === version) {
          this.classifierVersionDetail = { classifier_version: version, error: String(error) };
        }
      } finally {
        if (this.restoreClassifierVersion === version) {
          this.classifierVersionLoading = false;
        }
      }
    },
    async loadTrainingRunStatus() {
      const params = new URLSearchParams({ event_limit: "8", recent_limit: "5", log_lines: "8" });
      const root = String(this.trainingRoot || "").trim();
      if (root) {
        params.set("root", root);
      }
      try {
        const result = await this.api(`/api/training/status?${params.toString()}`);
        this.latestTrainingRun = result.run || null;
        this.latestTrainingProgress = result.progress || null;
        this.latestTrainingSampleSummary = result.sample_summary || null;
        this.latestTrainingEvents = result.events || [];
        this.latestTrainingLock = result.lock || null;
        this.latestTrainingRecentRuns = result.recent_runs || [];
        this.latestTrainingLog = result.log || null;
        return;
      } catch {
        this.latestTrainingProgress = null;
        this.latestTrainingLock = null;
        this.latestTrainingRecentRuns = [];
        this.latestTrainingLog = null;
      }
      const result = await this.api("/api/training/runs/latest");
      this.latestTrainingRun = result.latest;
      this.latestTrainingProgress = null;
      this.latestTrainingSampleSummary = null;
      this.latestTrainingEvents = [];
      this.latestTrainingLog = null;
      if (this.latestTrainingRun?.id) {
        try {
          const samples = await this.api(`/api/training/runs/${this.latestTrainingRun.id}/samples?limit=1`);
          this.latestTrainingSampleSummary = samples.summary || null;
        } catch {
          this.latestTrainingSampleSummary = null;
        }
        try {
          const events = await this.api(`/api/training/runs/${this.latestTrainingRun.id}/events?limit=8`);
          this.latestTrainingEvents = events.events || [];
        } catch {
          this.latestTrainingEvents = [];
        }
      }
    },
    async loadEvaluationReports() {
      const result = await this.api("/api/evaluation/reports");
      this.evaluationReports = result.reports || [];
      const refs = this.evaluationReports.map((item) => this.reportRef(item)).filter(Boolean);
      if (this.evaluationBaseline && !refs.includes(this.evaluationBaseline)) {
        this.evaluationBaseline = "";
      }
      if (this.evaluationCandidate && !refs.includes(this.evaluationCandidate)) {
        this.evaluationCandidate = "";
      }
      if (!this.evaluationCandidate && refs.length > 0) {
        this.evaluationCandidate = refs[0];
      }
      if (!this.evaluationBaseline && refs.length > 1) {
        this.evaluationBaseline = refs[1];
      }
    },
    async loadEvaluationComparisons(options = {}) {
      const result = await this.api("/api/evaluation/comparisons");
      this.evaluationComparisonReports = result.reports || [];
      if (this.evaluationComparisonReports.length) {
        if (!this.evaluationComparison || options.latest) {
          this.evaluationComparison = this.evaluationComparisonReports[0];
        }
      } else {
        this.evaluationComparison = null;
      }
    },
    async openEvaluationReportDetail(report = null) {
      const target = report || this.latestEvaluationReport;
      const name = target?.name || this.reportRef(target);
      if (!name) {
        this.toast("暂无可查看的评估报告", "warning");
        return;
      }
      this.evaluationReportDialogVisible = true;
      this.evaluationReportLoading = true;
      try {
        this.evaluationReportDetail = await this.api(`/api/evaluation/reports/${encodeURIComponent(name)}`);
      } catch (error) {
        this.toast(String(error), "error");
      } finally {
        this.evaluationReportLoading = false;
      }
    },
    evaluationReportMetricRows(report) {
      const summary = report?.summary || {};
      return [
        { label: "准确率", value: this.formatPercent(summary.accuracy) },
        { label: "unknown", value: this.formatPercent(summary.unknown_rate) },
        { label: "误识别", value: this.formatPercent(summary.misidentify_rate) },
        { label: "样本", value: `${this.formatNumber(summary.evaluated || 0)} / ${this.formatNumber(summary.files || 0)}` },
      ];
    },
    evaluationReportPeopleRows(report, limit = 18) {
      const people = Array.isArray(report?.people) ? report.people : [];
      return [...people]
        .sort((left, right) => {
          const wrongDelta = Number(right.wrong || 0) - Number(left.wrong || 0);
          if (wrongDelta) {
            return wrongDelta;
          }
          const unknownDelta = Number(right.unknown_rate || 0) - Number(left.unknown_rate || 0);
          if (unknownDelta) {
            return unknownDelta;
          }
          const accuracyDelta = Number(left.accuracy || 0) - Number(right.accuracy || 0);
          if (accuracyDelta) {
            return accuracyDelta;
          }
          return Number(right.evaluated || 0) - Number(left.evaluated || 0);
        })
        .slice(0, limit);
    },
    evaluationReportItems(report, key, limit = 12) {
      const items = Array.isArray(report?.[key]) ? report[key] : [];
      return items.slice(0, limit);
    },
    async loadHoldoutManifests() {
      const result = await this.api("/api/evaluation/holdouts");
      this.holdoutReports = result.holdouts || [];
      const values = this.holdoutReports.flatMap((item) => [item.path, item.name]).filter(Boolean);
      if (this.holdoutManifest && !values.includes(this.holdoutManifest)) {
        this.holdoutManifest = "";
      }
    },
    async loadCalibrationReports() {
      const result = await this.api("/api/evaluation/calibrations");
      this.calibrationReports = result.reports || [];
    },
    promoteLatestEvaluationReport() {
      const refs = this.evaluationReports.map((item) => this.reportRef(item)).filter(Boolean);
      if (!refs.length) {
        return;
      }
      const latest = refs[0];
      const previousCandidate = this.evaluationCandidate;
      if (previousCandidate && previousCandidate !== latest && refs.includes(previousCandidate)) {
        this.evaluationBaseline = previousCandidate;
      } else if (refs[1]) {
        this.evaluationBaseline = refs[1];
      }
      this.evaluationCandidate = latest;
      this.evaluationComparison = null;
    },
    async loadClusters() {
      const result = await this.api(`/api/clusters?q=${encodeURIComponent(this.search)}`);
      this.clusters = result.clusters;
      if (this.currentClusterId !== "all" && !this.clusters.some((item) => String(item.id) === String(this.currentClusterId))) {
        this.currentClusterId = this.clusters[0]?.id || "unclassified";
      }
    },
    async loadClusterDetail() {
      if (!this.currentCluster) {
        this.clusterDetail = null;
        this.similarClusters = [];
        return;
      }
      this.clusterDetail = await this.api(`/api/clusters/${this.currentClusterId}/detail`);
      await this.loadSimilarClusters();
    },
    async loadSimilarClusters() {
      if (!this.numericCurrentClusterId) {
        this.similarClusters = [];
        return;
      }
      this.similarLoading = true;
      try {
        const result = await this.api(`/api/clusters/${this.numericCurrentClusterId}/similar?limit=5`);
        this.similarClusters = result.clusters;
      } finally {
        this.similarLoading = false;
      }
    },
    async loadOperations() {
      const result = await this.api("/api/operations/recent?limit=10");
      this.operations = result.operations;
    },
    async loadOperationLog() {
      const result = await this.api("/api/operations?limit=100");
      this.operationLog = result.operations;
      this.operationLogTotal = result.total;
    },
    async loadTaskErrors(taskId = this.task?.id || "") {
      const query = taskId ? `?task_id=${encodeURIComponent(taskId)}&limit=100` : "?limit=100";
      const result = await this.api(`/api/tasks/errors${query}`);
      this.taskErrors = result.errors;
      this.taskErrorTotal = result.total;
    },
    async loadScanPreflight(root = this.scanRoot) {
      if (!root || !root.trim()) {
        this.toast("请先选择目录", "warning");
        return;
      }
      this.scanPreflightLoading = true;
      try {
        this.scanPreflight = await this.api(`/api/scan/preflight?root=${encodeURIComponent(root.trim())}`);
      } finally {
        this.scanPreflightLoading = false;
      }
    },
    async browseDirectory(path = "") {
      this.directoryLoading = true;
      this.directoryError = "";
      try {
        const result = await this.api(`/api/filesystem/directories?path=${encodeURIComponent(path || "")}`);
        this.directoryPath = result.path || "";
        this.directoryParent = result.parent || null;
        this.directoryChildren = result.children || [];
        this.directoryError = result.error || "";
      } catch (error) {
        this.directoryError = String(error);
      } finally {
        this.directoryLoading = false;
      }
    },
    async loadFaces(restoreScroll = false) {
      this.loading = true;
      try {
        const url = `/api/clusters/${this.currentClusterId}/faces?page=${this.page}&per_page=${this.perPage}&q=${encodeURIComponent(this.search)}&quality=${this.qualityFilter}`;
        const result = await this.api(url);
        this.faces = result.faces;
        this.total = result.total;
        this.selectedIds = this.selectedIds.filter((id) => this.faces.some((face) => face.id === id));
        await nextTick();
        if (restoreScroll) {
          const saved = Number(storage.get("fam.scrollTop", "0"));
          if (this.$refs.galleryScroller) {
            this.$refs.galleryScroller.scrollTop = saved;
          }
        }
      } finally {
        this.loading = false;
      }
    },
    async refreshAll() {
      await this.loadStatus();
      await this.loadLibraries();
      await this.loadWorkbench();
      await this.loadClusters();
      await this.loadFaces();
      await this.loadClusterDetail();
      await this.loadOperations();
      await this.loadBackups();
      await this.loadFaceModelStatus();
      await this.loadFaceModelVersions();
      await this.loadFaceModelEvents();
      await this.loadClassifierVersions();
      await this.loadClassifierEvents();
      await this.loadTrainingRunStatus();
      await this.loadHoldoutManifests();
      await this.loadEvaluationReports();
      await this.loadCalibrationReports();
      await this.loadFaceModelConfusions();
      await this.loadFaceModelReadiness();
      await this.loadFaceModelQualityPlan();
      await this.loadFaceModelRepairQueue();
      await this.loadSystemDiagnostics();
    },
    async startScan() {
      if (!this.scanRoot.trim()) {
        this.toast("请输入要扫描的目录", "warning");
        return;
      }
      if (!window.confirm(`确认扫描目录 ${this.scanRoot.trim()}？系统只会写入本地数据库和缓存，不会移动或删除原始媒体。`)) {
        return;
      }
      this.task = await this.api("/api/scan", {
        method: "POST",
        body: JSON.stringify({ root: this.scanRoot.trim(), only_new: false, recluster: true }),
      });
      storage.set("fam.wizardDone", "1");
      this.wizardVisible = false;
      this.toast("扫描已开始", "success");
    },
    async startNewOnlyScan() {
      if (!this.scanRoot.trim()) {
        this.toast("请输入要扫描的目录", "warning");
        return;
      }
      if (!window.confirm(`确认只扫描新增媒体？目录：${this.scanRoot.trim()}。系统不会移动或删除原始媒体。`)) {
        return;
      }
      this.task = await this.api("/api/scan", {
        method: "POST",
        body: JSON.stringify({ root: this.scanRoot.trim(), only_new: true, recluster: true }),
      });
      this.toast("仅新增扫描已开始", "success");
    },
    async scanAllLibraries(onlyNew = false) {
      const message = onlyNew
        ? "确认扫描全部已启用媒体库中的新增媒体？系统只会更新本地数据库和缓存。"
        : "确认重新扫描全部已启用媒体库？这可能耗时较长，但不会移动或删除原始媒体。";
      if (!window.confirm(message)) {
        return;
      }
      this.task = await this.api("/api/libraries/scan", {
        method: "POST",
        body: JSON.stringify({ only_new: onlyNew, recluster: true }),
      });
      this.toast(onlyNew ? "全部媒体库新增扫描已开始" : "全部媒体库扫描已开始", "success");
    },
    async scanLibrary(library, onlyNew = false) {
      const action = onlyNew ? "扫描新增媒体" : "重新扫描媒体库";
      if (!window.confirm(`确认${action}：${library.name}？系统不会移动或删除原始媒体。`)) {
        return;
      }
      this.task = await this.api(`/api/libraries/${library.id}/actions/scan`, {
        method: "POST",
        body: JSON.stringify({ only_new: onlyNew, recluster: true }),
      });
      this.libraryDialogVisible = false;
      this.toast(`${library.name} 扫描已开始`, "success");
    },
    async loadTrainingPreflight(showToast = false) {
      const root = this.trainingRoot.trim();
      if (!root) {
        this.toast("请输入已整理好的人物文件夹根目录", "warning");
        return null;
      }
      const params = new URLSearchParams({ root });
      const maxFilesText = String(this.trainingMaxFiles || "").trim();
      const maxFiles = Number(maxFilesText);
      if (maxFilesText && Number.isFinite(maxFiles) && maxFiles > 0) {
        params.set("max_files", String(Math.floor(maxFiles)));
      }
      if (this.holdoutManifest) {
        params.set("exclude_holdout_manifest", this.holdoutManifest);
      }
      this.trainingPreflightBusy = true;
      try {
        const result = await this.api(`/api/training/preflight?${params.toString()}`);
        this.trainingPreflight = result;
        if (showToast) {
          this.toast(this.trainingPreflightSummary, result.allowed ? "success" : "warning");
        }
        return result;
      } catch (error) {
        this.trainingPreflight = null;
        if (showToast) {
          this.toast(String(error), "error");
        }
        throw error;
      } finally {
        this.trainingPreflightBusy = false;
      }
    },
    async startLabeledTraining() {
      const root = this.trainingRoot.trim();
      if (!root) {
        this.toast("请输入已整理好的人物文件夹根目录", "warning");
        return;
      }
      const payload = {
        root,
        assign_mode: this.trainingAssignMode,
        resume: true,
        export_index: !this.trainingSafeMode,
        apply_labels: !this.trainingSafeMode,
        progress_interval: 5,
      };
      const maxFilesText = String(this.trainingMaxFiles || "").trim();
      const maxFiles = Number(maxFilesText);
      if (maxFilesText && Number.isFinite(maxFiles) && maxFiles > 0) {
        payload.max_files = Math.floor(maxFiles);
      }
      if (this.holdoutManifest) {
        payload.exclude_holdout_manifest = this.holdoutManifest;
      }
      let preflight = null;
      try {
        preflight = await this.loadTrainingPreflight(false);
      } catch (error) {
        this.toast(String(error), "error");
        return;
      }
      if (!preflight?.allowed) {
        this.toast(preflight?.message || this.trainingPreflightSummary, "warning");
        return;
      }
      const limitText = payload.max_files ? `上限 ${payload.max_files} 个文件` : "不限制文件数量";
      const holdoutText = this.holdoutManifest ? `会排除当前 holdout：${this.currentHoldoutReport?.name || this.holdoutManifest}。` : "未选择 holdout。";
      const modeText = this.trainingSafeMode
        ? "安全烟测：只写训练记录和样本决策，不改人脸归属，不导出模型索引。"
        : "正式训练：会写入本地数据库并更新私人模型索引，不会修改原始媒体。";
      const smokeCoverageText = (() => {
        const smoke = preflight.smoke_run || {};
        const required = Number(preflight.smoke_required_label_count || 0);
        const covered = Number(smoke.label_count || 0);
        if (!required || !covered) return "";
        return `，覆盖 ${this.formatNumber(covered)}/${this.formatNumber(required)} 人物`;
      })();
      const smokeGuardText = preflight.requires_smoke
        ? `已通过 smoke ${this.shortRunId(preflight.smoke_run?.id)}${smokeCoverageText}。`
        : "本次可作为小样本烟测记录。";
      if (!window.confirm(`确认开始状态化训练？目录：${root}，${limitText}。${holdoutText}${modeText}${smokeGuardText}`)) {
        return;
      }
      this.trainingBusy = true;
      try {
        this.task = await this.api("/api/training/start", {
          method: "POST",
          body: JSON.stringify(payload),
        });
        this.toast("状态化训练已开始", "success");
        await this.loadTrainingRunStatus();
      } catch (error) {
        this.toast(String(error), "error");
      } finally {
        this.trainingBusy = false;
      }
    },
    async createHoldoutManifest() {
      const root = this.evaluationRoot.trim();
      if (!root) {
        this.toast("请输入用于生成 holdout 的人物文件夹根目录", "warning");
        return;
      }
      const maxFilesText = String(this.evaluationMaxFiles || this.trainingMaxFiles || "").trim();
      const maxFiles = Number(maxFilesText);
      const sourceMaxFilesText = String(this.holdoutSourceMaxFiles || "").trim();
      const sourceMaxFiles = Number(sourceMaxFilesText);
      const ratio = Number(String(this.holdoutRatio || "").trim());
      const perPerson = Number(String(this.holdoutPerPerson || "").trim());
      if (sourceMaxFilesText && (!Number.isFinite(sourceMaxFiles) || sourceMaxFiles < 2)) {
        this.toast("holdout 源上限至少为 2，或留空", "warning");
        return;
      }
      if (!Number.isFinite(ratio) || ratio < 0 || ratio > 1) {
        this.toast("holdout 比例需要在 0 到 1 之间", "warning");
        return;
      }
      if (!Number.isFinite(perPerson) || perPerson < 1) {
        this.toast("每人 holdout 数量至少为 1", "warning");
        return;
      }
      const payload = {
        root,
        ratio,
        per_person: Math.floor(perPerson),
        min_files_per_person: 2,
        seed: "face-album-manager-ui",
      };
      if (maxFilesText && Number.isFinite(maxFiles) && maxFiles > 0) {
        payload.max_files = Math.floor(maxFiles);
      }
      if (sourceMaxFilesText) {
        payload.source_max_files = Math.floor(sourceMaxFiles);
      }
      const sourceLimitText = sourceMaxFilesText ? `源样本先限制为 ${Math.floor(sourceMaxFiles)} 个文件，` : "";
      if (!window.confirm(`确认生成 holdout 清单？目录：${root}。${sourceLimitText}系统只会写 exports/holdout_*.json，不移动、不复制、不改名原始媒体。`)) {
        return;
      }
      this.holdoutBusy = true;
      try {
        const result = await this.api("/api/evaluation/holdout", {
          method: "POST",
          body: JSON.stringify(payload),
        });
        this.holdoutManifest = result.manifest_path || "";
        await this.loadHoldoutManifests();
        const selectedLabels = result.selected_label_count ?? result.label_count ?? 0;
        this.toast(`holdout 已生成：${this.formatNumber(result.selected_files || 0)} 文件 · ${this.formatNumber(selectedLabels)} 人物`, "success");
      } catch (error) {
        this.toast(String(error), "error");
      } finally {
        this.holdoutBusy = false;
      }
    },
    async trainingRunAction(action) {
      if (!this.latestTrainingRun?.id) {
        return;
      }
      if (action === "cancel" && !window.confirm("确认取消当前训练任务？已写入的训练样本会保留。")) {
        return;
      }
      this.trainingBusy = true;
      try {
        const result = await this.api(`/api/training/runs/${this.latestTrainingRun.id}/${action}`, {
          method: "POST",
          body: "{}",
        });
        this.latestTrainingRun = result.run;
        const labels = { pause: "训练已暂停", resume: "训练已继续", cancel: "训练已取消" };
        this.toast(labels[action] || "训练状态已更新", "success");
        await this.loadTrainingRunStatus();
      } catch (error) {
        this.toast(String(error), "error");
      } finally {
        this.trainingBusy = false;
      }
    },
    async startEvaluationReport() {
      const root = this.evaluationRoot.trim();
      if (!root && !this.holdoutManifest) {
        this.toast("请输入评估人物文件夹根目录或选择 holdout 清单", "warning");
        return;
      }
      const payload = { root, min_quality: 0.25 };
      if (this.holdoutManifest) {
        payload.holdout_manifest = this.holdoutManifest;
      }
      const maxFilesText = String(this.evaluationMaxFiles || "").trim();
      const maxFiles = Number(maxFilesText);
      if (maxFilesText && Number.isFinite(maxFiles) && maxFiles > 0) {
        payload.max_files = Math.floor(maxFiles);
      }
      if (this.evaluationModelVersion && this.evaluationModelVersion !== "current") {
        payload.model_version = this.evaluationModelVersion;
      }
      this.evaluationBusy = true;
      try {
        this.task = await this.api("/api/evaluation/start", {
          method: "POST",
          body: JSON.stringify(payload),
        });
        this.pendingEvaluationTaskId = this.task?.id || "";
        this.faceModelReviewLastAction = "评估任务已开始，完成后会刷新模型门禁。";
        this.toast("评估任务已开始", "success");
      } catch (error) {
        this.toast(String(error), "error");
      } finally {
        this.evaluationBusy = false;
      }
    },
    async startCalibrationReport() {
      const root = this.evaluationRoot.trim();
      if (!root && !this.holdoutManifest) {
        this.toast("请输入校准人物文件夹根目录或选择 holdout 清单", "warning");
        return;
      }
      const payload = { root, min_quality: 0.25 };
      if (this.holdoutManifest) {
        payload.holdout_manifest = this.holdoutManifest;
      }
      const maxFilesText = String(this.evaluationMaxFiles || "").trim();
      const maxFiles = Number(maxFilesText);
      if (maxFilesText && Number.isFinite(maxFiles) && maxFiles > 0) {
        payload.max_files = Math.floor(maxFiles);
      }
      if (this.evaluationModelVersion && this.evaluationModelVersion !== "current") {
        payload.model_version = this.evaluationModelVersion;
      }
      this.calibrationBusy = true;
      try {
        this.task = await this.api("/api/evaluation/calibrate", {
          method: "POST",
          body: JSON.stringify(payload),
        });
        this.pendingCalibrationTaskId = this.task?.id || "";
        this.toast("阈值校准任务已开始", "success");
      } catch (error) {
        this.toast(String(error), "error");
      } finally {
        this.calibrationBusy = false;
      }
    },
    async applyLatestCalibration() {
      const report = this.latestCalibrationReport;
      if (!report?.name) {
        this.toast("暂无可应用的校准报告", "warning");
        return;
      }
      const blockedReason = this.latestCalibrationApplyDisabledReason;
      if (blockedReason) {
        this.toast(blockedReason, "warning");
        return;
      }
      if (!window.confirm(`确认把校准报告 ${report.name} 应用到当前私人模型？这会生成新的模型版本。`)) {
        return;
      }
      this.faceModelBusy = true;
      try {
        const result = await this.api("/api/face-model/apply-calibration", {
          method: "POST",
          body: JSON.stringify({ report: report.name }),
        });
        this.faceModel = result.status;
        await this.loadCalibrationReports();
        await this.loadFaceModelVersions();
        await this.loadFaceModelEvents();
        await this.loadFaceModelConfusions();
        await this.loadFaceModelReadiness();
        await this.loadFaceModelQualityPlan();
        this.toast(`校准已应用：${result.model_version}`, "success");
      } catch (error) {
        this.toast(String(error), "error");
      } finally {
        this.faceModelBusy = false;
      }
    },
    async exportHardNegativeCandidate() {
      const report = this.latestCalibrationReport;
      if (!report?.name) {
        this.toast("暂无可导出的 hard negative 候选", "warning");
        return;
      }
      const blockedReason = this.latestHardNegativeCandidateDisabledReason;
      if (blockedReason) {
        this.toast(blockedReason, "warning");
        return;
      }
      if (!window.confirm(`确认从校准报告 ${report.name} 导出 hard negative 候选版本？这不会替换当前模型。`)) {
        return;
      }
      this.faceModelBusy = true;
      try {
        const result = await this.api("/api/face-model/export-hard-negative-candidate", {
          method: "POST",
          body: JSON.stringify({ report: report.name }),
        });
        await this.loadFaceModelVersions();
        await this.loadFaceModelEvents();
        await this.loadFaceModelReadiness();
        await this.loadFaceModelQualityPlan();
        if (result.model_version) {
          this.evaluationModelVersion = result.model_version;
        }
        const metrics = result.candidate_metrics || {};
        this.toast(`候选版本已导出：${result.model_version} · wrong ${this.formatNumber(metrics.wrong || 0)} · unknown ${this.formatPercent(metrics.unknown_rate)}`, "success");
      } catch (error) {
        this.toast(String(error), "error");
      } finally {
        this.faceModelBusy = false;
      }
    },
    async compareEvaluationReports() {
      if (!this.evaluationBaseline || !this.evaluationCandidate) {
        this.toast("请选择两份评估报告", "warning");
        return;
      }
      if (this.evaluationBaseline === this.evaluationCandidate) {
        this.toast("基线和候选报告不能相同", "warning");
        return;
      }
      this.evaluationCompareBusy = true;
      try {
        this.evaluationComparison = await this.api("/api/evaluation/compare", {
          method: "POST",
          body: JSON.stringify({
            baseline: this.evaluationBaseline,
            candidate: this.evaluationCandidate,
          }),
        });
        await this.loadEvaluationComparisons({ latest: true });
        this.toast("评估报告已比较", "success");
      } catch (error) {
        this.toast(String(error), "error");
      } finally {
        this.evaluationCompareBusy = false;
      }
    },
    async addLibrary() {
      if (!this.newLibrary.path.trim()) {
        this.toast("请输入媒体库目录", "warning");
        return;
      }
      if (!window.confirm(`确认添加媒体库 ${this.newLibrary.path.trim()}？这只会保存本地配置，不会立即移动或删除文件。`)) {
        return;
      }
      await this.api("/api/libraries", {
        method: "POST",
        body: JSON.stringify(this.newLibrary),
      });
      this.newLibrary = { name: "", path: "", enabled: false };
      await this.loadLibraries();
      this.toast("媒体库已保存", "success");
    },
    async openDirectoryPicker(target, startPath = "") {
      this.directoryTarget = target;
      this.directoryDialogVisible = true;
      await this.browseDirectory(startPath || "");
    },
    chooseDirectory(path) {
      if (this.directoryTarget === "newLibrary") {
        this.newLibrary.path = path;
        if (!this.newLibrary.name) {
          const normalized = path.replace(/[\\/]$/, "");
          const parts = normalized.split(/[\\/]/);
          this.newLibrary.name = parts[parts.length - 1] || path;
        }
      } else if (this.directoryTarget === "trainingRoot") {
        this.trainingRoot = path;
      } else if (this.directoryTarget === "evaluationRoot") {
        this.evaluationRoot = path;
      } else {
        this.scanRoot = path;
        this.loadScanPreflight(path);
      }
      this.directoryDialogVisible = false;
    },
    async toggleLibrary(library) {
      const enabled = !library.enabled;
      if (!window.confirm(`确认${enabled ? "启用" : "禁用"}媒体库「${library.name}」？这会写入本地数据库配置。`)) {
        return;
      }
      await this.api(`/api/libraries/${library.id}`, {
        method: "PATCH",
        body: JSON.stringify({ enabled }),
      });
      await this.loadLibraries();
    },
    dismissWizard() {
      storage.set("fam.wizardDone", "1");
      this.wizardVisible = false;
    },
    async startRecluster() {
      if (!window.confirm("确认重新聚类当前人脸 embedding？这会写入本地数据库，但不会移动或删除原始媒体。")) {
        return;
      }
      this.task = await this.api("/api/recluster", { method: "POST", body: "{}" });
      this.toast("聚类已开始", "success");
    },
    async taskAction(action) {
      if (!this.task?.id) {
        return;
      }
      this.task = await this.api(`/api/tasks/${this.task.id}/${action}`, { method: "POST", body: "{}" });
      if (action === "retry") {
        this.toast("已重新提交任务", "success");
      }
    },
    async loadLatestTask() {
      try {
        const previousRunId = this.latestTrainingRun?.id || "";
        const previousRunStatus = this.latestTrainingRun?.status || "";
        let refreshedFull = false;
        const result = await this.api("/api/tasks/latest");
        if (result.latest) {
          this.task = result.latest;
          if (["completed", "failed", "cancelled"].includes(result.latest.state) && this.lastRefreshedTaskId !== result.latest.id) {
            const finishedFaceModelExportTask = this.pendingFaceModelExportTaskId && this.pendingFaceModelExportTaskId === result.latest.id;
            const finishedClassifierTask = this.pendingClassifierTaskId && this.pendingClassifierTaskId === result.latest.id;
            const finishedEvaluationTask = this.pendingEvaluationTaskId && this.pendingEvaluationTaskId === result.latest.id;
            const finishedCalibrationTask = this.pendingCalibrationTaskId && this.pendingCalibrationTaskId === result.latest.id;
            this.lastRefreshedTaskId = result.latest.id;
            await this.refreshAll();
            refreshedFull = true;
            if (finishedFaceModelExportTask) {
              if (result.latest.state === "completed") {
                this.faceModelReviewDirty = false;
                this.faceModelReviewLastAction = "特征索引已更新，下一步重新生成评估报告。";
                await this.loadFaceModelEvents();
              }
              this.pendingFaceModelExportTaskId = "";
            }
            if (finishedClassifierTask) {
              this.pendingClassifierTaskId = "";
              await this.loadFaceModelStatus();
              await this.loadFaceModelReadiness();
              await this.loadFaceModelQualityPlan();
              await this.loadClassifierVersions();
              await this.loadClassifierEvents();
            }
            if (finishedEvaluationTask) {
              if (result.latest.state === "completed") {
                this.promoteLatestEvaluationReport();
                this.faceModelReviewLastAction = "最新评估报告已生成，请按门禁结果继续复核或应用。";
              }
              this.pendingEvaluationTaskId = "";
            }
            if (finishedCalibrationTask) {
              this.pendingCalibrationTaskId = "";
            }
          }
        }
        if (!refreshedFull) {
          await this.loadTrainingRunStatus();
          const nextRunStatus = this.latestTrainingRun?.status || "";
          if (
            previousRunId
            && previousRunId === this.latestTrainingRun?.id
            && ["pending", "running", "paused"].includes(previousRunStatus)
            && ["completed", "failed", "cancelled"].includes(nextRunStatus)
          ) {
            await this.loadFaceModelStatus();
            await this.loadFaceModelConfusions();
            await this.loadEvaluationReports();
            await this.loadCalibrationReports();
            await this.loadFaceModelEvents();
            await this.loadFaceModelReadiness();
            await this.loadFaceModelQualityPlan();
          }
        }
      } catch {
        return;
      }
    },
    openEvents() {
      if (this.eventSource) {
        this.eventSource.close();
      }
      this.eventSource = new EventSource("/api/events");
      this.eventSource.onmessage = (event) => {
        const data = JSON.parse(event.data);
        if (data.latest) {
          this.task = data.latest;
        }
      };
    },
    async selectCluster(id, quality = "all", options = {}) {
      if (!options.keepReviewSession) {
        this.clearReviewSession();
      }
      this.currentClusterId = id;
      this.qualityFilter = quality;
      this.page = 1;
      this.selectedIds = [];
      this.lastSelectedIndex = null;
      await this.loadFaces(true);
      await this.loadClusterDetail();
    },
    async selectWorkbench(kind) {
      if (kind === "pendingFaces") {
        await this.openPendingFaceQueue("all");
      } else if (kind === "unclassified") {
        await this.selectCluster("unclassified", "all");
      } else if (kind === "low") {
        await this.loadReviewQueue("low");
        this.reviewQueueDialogVisible = true;
      } else if (kind === "high") {
        await this.loadReviewQueue("high");
        this.reviewQueueDialogVisible = true;
      } else if (kind === "confirmed") {
        await this.selectCluster("all", "confirmed");
      } else {
        await this.loadMixedClusters();
        this.mixedDialogVisible = true;
        await this.selectCluster("all", "mixed");
      }
    },
    async selectMixedCluster(cluster) {
      this.mixedDialogVisible = false;
      await this.selectCluster(cluster.id, "all");
    },
    async selectReviewCluster(cluster) {
      this.reviewQueueDialogVisible = false;
      this.reviewQueueActive = true;
      this.reviewQueueCurrentId = String(cluster.id);
      await this.selectCluster(cluster.id, "all", { keepReviewSession: true });
    },
    async openCurrentReviewQueue() {
      await this.loadReviewQueue(this.reviewQueueKind);
      this.reviewQueueDialogVisible = true;
    },
    async openPendingFaceQueue(kind = null) {
      await this.loadPendingFaceQueue(kind || this.pendingFaceQueueKind);
      this.pendingFaceQueueDialogVisible = true;
    },
    selectPendingFace(face) {
      if (!this.pendingFaceReviewActive) {
        this.pendingFaceReviewDoneIds = [];
      }
      this.pendingFaceReviewActive = true;
      this.pendingFaceCurrentId = String(face.id);
      this.pendingFaceQueueDialogVisible = false;
      this.openFaceAssign(face, { pendingQueue: true });
    },
    closeFaceAssign() {
      this.assignDialogVisible = false;
      this.assignFromPendingQueue = false;
      if (this.pendingFaceReviewActive) {
        this.pendingFaceQueueDialogVisible = true;
      }
    },
    stopPendingFaceReview() {
      this.pendingFaceReviewActive = false;
      this.pendingFaceCurrentId = "";
      this.pendingFaceReviewDoneIds = [];
      this.assignFromPendingQueue = false;
      this.assignDialogVisible = false;
      this.pendingFaceQueueDialogVisible = true;
    },
    async navigateReviewQueue(step) {
      if (!this.reviewQueueActive) {
        return;
      }
      if (!this.reviewQueue.length) {
        await this.loadReviewQueue(this.reviewQueueKind);
      }
      if (!this.reviewQueue.length) {
        this.toast("当前队列已处理完成", "info");
        return;
      }
      const currentIndex = this.reviewQueueIndex >= 0 ? this.reviewQueueIndex : (step > 0 ? -1 : this.reviewQueue.length);
      const nextIndex = Math.min(this.reviewQueue.length - 1, Math.max(0, currentIndex + step));
      if (nextIndex === currentIndex) {
        this.toast(step > 0 ? "已经是最后一位" : "已经是第一位", "info");
        return;
      }
      await this.selectReviewCluster(this.reviewQueue[nextIndex]);
    },
    async confirmAndNextReview() {
      if (!this.numericCurrentClusterId) {
        return;
      }
      const currentId = Number(this.numericCurrentClusterId);
      const currentIndex = this.reviewQueueIndex >= 0 ? this.reviewQueueIndex : 0;
      await this.setCurrentReviewStatus("confirmed", { refresh: false, quiet: true });
      await this.loadWorkbench();
      await this.loadClusters();
      await this.loadOperations();
      await this.loadReviewQueue(this.reviewQueueKind);
      const nextIndex = Math.min(currentIndex, this.reviewQueue.length - 1);
      const nextCluster = this.reviewQueue.find((cluster, index) => index >= nextIndex && Number(cluster.id) !== currentId)
        || this.reviewQueue.find((cluster) => Number(cluster.id) !== currentId);
      if (nextCluster) {
        this.toast("已确认，进入下一位", "success");
        await this.selectReviewCluster(nextCluster);
      } else {
        this.reviewQueueActive = false;
        this.reviewQueueCurrentId = "";
        this.toast("这个队列已经处理完成", "success");
        await this.refreshAll();
      }
    },
    async runSearch() {
      this.page = 1;
      await this.loadClusters();
      await this.loadFaces(true);
      await this.loadClusterDetail();
    },
    changePage(nextPage) {
      this.page = Math.min(this.totalPages, Math.max(1, nextPage));
      this.selectedIds = [];
      this.loadFaces(true);
    },
    toggleFace(event, index, face) {
      const id = face.id;
      if (event.shiftKey && this.lastSelectedIndex !== null) {
        const start = Math.min(this.lastSelectedIndex, index);
        const end = Math.max(this.lastSelectedIndex, index);
        const ids = this.faces.slice(start, end + 1).map((item) => item.id);
        this.selectedIds = Array.from(new Set([...this.selectedIds, ...ids]));
      } else if (event.ctrlKey || event.metaKey) {
        if (this.selectedIds.includes(id)) {
          this.selectedIds = this.selectedIds.filter((item) => item !== id);
        } else {
          this.selectedIds = [...this.selectedIds, id];
        }
        this.lastSelectedIndex = index;
      } else {
        this.selectedIds = [id];
        this.lastSelectedIndex = index;
      }
    },
    startBox(event) {
      if (event.button !== 0 || event.target.closest(".face-card")) {
        return;
      }
      const bounds = this.$refs.gallery.getBoundingClientRect();
      this.dragStart = { x: event.clientX - bounds.left, y: event.clientY - bounds.top };
      this.isDragging = true;
      this.selectionBox = { left: this.dragStart.x, top: this.dragStart.y, width: 0, height: 0 };
    },
    moveBox(event) {
      if (!this.isDragging || !this.dragStart) {
        return;
      }
      const bounds = this.$refs.gallery.getBoundingClientRect();
      const x = event.clientX - bounds.left;
      const y = event.clientY - bounds.top;
      this.selectionBox = {
        left: Math.min(this.dragStart.x, x),
        top: Math.min(this.dragStart.y, y),
        width: Math.abs(x - this.dragStart.x),
        height: Math.abs(y - this.dragStart.y),
      };
      this.selectCardsInBox();
    },
    endBox() {
      this.isDragging = false;
      this.dragStart = null;
      this.selectionBox = null;
    },
    selectCardsInBox() {
      if (!this.selectionBox) {
        return;
      }
      const box = this.selectionBox;
      const galleryBounds = this.$refs.gallery.getBoundingClientRect();
      const selected = [];
      for (const node of this.$refs.gallery.querySelectorAll(".face-card")) {
        const rect = node.getBoundingClientRect();
        const local = {
          left: rect.left - galleryBounds.left,
          right: rect.right - galleryBounds.left,
          top: rect.top - galleryBounds.top,
          bottom: rect.bottom - galleryBounds.top,
        };
        const intersects = local.left < box.left + box.width && local.right > box.left && local.top < box.top + box.height && local.bottom > box.top;
        if (intersects) {
          selected.push(Number(node.dataset.faceId));
        }
      }
      this.selectedIds = selected;
    },
    async moveSelected(target = this.moveTarget) {
      if (!this.canMove) {
        return;
      }
      const clusterId = target === "unclassified" ? null : Number(target);
      const targetName = target === "unclassified"
        ? "未分类"
        : (this.clusters.find((cluster) => String(cluster.id) === String(target))?.name || `人物 ${target}`);
      if (!window.confirm(`确认把选中的 ${this.formatNumber(this.selectedCount)} 张人脸移动到「${targetName}」？操作会写入数据库，可在最近操作中撤销。`)) {
        return;
      }
      await this.api("/api/faces/move", {
        method: "POST",
        body: JSON.stringify({ face_ids: this.selectedIds, target_cluster_id: clusterId }),
      });
      this.toast("已写入数据库", "success");
      this.selectedIds = [];
      await this.refreshAll();
    },
    async createPersonFromSelection() {
      if (!this.canMove) {
        return;
      }
      const name = window.prompt("人物名称", "");
      if (!window.confirm(`确认用选中的 ${this.formatNumber(this.selectedCount)} 张人脸创建新人物「${name || "自动命名"}」？操作会写入数据库，可在最近操作中撤销。`)) {
        return;
      }
      await this.api("/api/faces/move", {
        method: "POST",
        body: JSON.stringify({ face_ids: this.selectedIds, create_new: true, new_name: name || null }),
      });
      this.toast("已创建人物", "success");
      this.selectedIds = [];
      await this.refreshAll();
    },
    async mergeCurrentIntoTarget() {
      if (!this.numericCurrentClusterId || !this.mergeTargetId) {
        this.toast("请选择要合并到的人物", "warning");
        return;
      }
      const target = this.renameOptions.find((item) => String(item.id) === String(this.mergeTargetId))
        || this.clusters.find((cluster) => String(cluster.id) === String(this.mergeTargetId));
      await this.mergeCurrentIntoCluster(this.mergeTargetId, target?.name || "");
    },
    async mergeCurrentIntoCluster(targetId, targetName = "") {
      const sourceId = this.numericCurrentClusterId;
      const target = Number(targetId);
      if (!sourceId || !Number.isFinite(target) || target <= 0 || target === sourceId) {
        return;
      }
      const label = targetName || `人物 ${target}`;
      if (!window.confirm(`确认把「${this.currentCluster?.name || "当前人物"}」合并到「${label}」？操作会写入数据库，可在最近操作中撤销。`)) {
        return;
      }
      this.renameBusy = true;
      try {
        await this.api("/api/clusters/merge", {
          method: "POST",
          body: JSON.stringify({
            source_cluster_ids: [sourceId],
            target_cluster_id: target,
          }),
        });
        this.toast(`已合并到「${label}」`, "success");
        this.currentClusterId = String(target);
        this.mergeTargetId = "";
        this.renameName = "";
        this.renameDialogVisible = false;
        await this.refreshAll();
      } catch (error) {
        this.toast(`合并失败：${error.message}`, "error");
      } finally {
        this.renameBusy = false;
      }
    },
    async loadPersonOptions(query = "") {
      this.renameOptionsLoading = true;
      try {
        const keyword = String(query || "").trim();
        const result = await this.api(`/api/persons?q=${encodeURIComponent(keyword)}&per_page=30&sort=faces`);
        this.renameOptions = (result.persons || []).map((person) => ({
          id: person.id ?? person.cluster_id,
          name: person.name,
          face_count: person.face_count ?? 0,
        }));
      } catch (error) {
        this.renameOptions = [];
      } finally {
        this.renameOptionsLoading = false;
      }
    },
    async onPersonPickerOpen(visible) {
      if (visible && this.renameOptions.length === 0) {
        await this.loadPersonOptions("");
      }
    },
    nameConflictFrom(error) {
      const structured = error?.payload?.detail ?? error?.payload;
      if (structured && structured.code === "name_taken") {
        return structured;
      }
      try {
        const text = String(error?.message || "");
        const start = text.indexOf("{");
        const payload = JSON.parse(start >= 0 ? text.slice(start) : text);
        const detail = payload?.detail ?? payload;
        if (detail && detail.code === "name_taken") {
          return detail;
        }
      } catch (parseError) {
        // not a structured conflict payload
      }
      return null;
    },
    async mergeCurrentIntoSuggested(cluster) {
      if (!this.numericCurrentClusterId || !cluster?.id) {
        return;
      }
      const ok = window.confirm(`确认把 ${this.currentCluster?.name || "当前人物"} 合并到 ${cluster.name}？`);
      if (!ok) {
        return;
      }
      await this.api("/api/clusters/merge", {
        method: "POST",
        body: JSON.stringify({
          source_cluster_ids: [this.numericCurrentClusterId],
          target_cluster_id: Number(cluster.id),
        }),
      });
      this.toast("人物已合并，可在最近操作里撤销", "success");
      this.currentClusterId = String(cluster.id);
      this.mergeTargetId = "";
      await this.refreshAll();
    },
    async undoLast() {
      if (!window.confirm("确认撤销最近一次可撤销操作？这会写入数据库。")) {
        return;
      }
      const result = await this.api("/api/operations/undo", { method: "POST", body: "{}" });
      if (result.ok) {
        this.toast("已撤销最近操作", "success");
        await this.refreshAll();
        if (this.operationLogVisible) {
          await this.loadOperationLog();
        }
      } else {
        this.toast(result.message || "没有可撤销操作", "info");
      }
    },
    async undoOperation(operation) {
      if (!window.confirm("确认撤销这一步操作？只允许按最近操作顺序撤销。")) {
        return;
      }
      const result = await this.api(`/api/operations/${operation.id}/undo`, { method: "POST", body: "{}" });
      if (result.ok) {
        this.toast("已撤销该步操作", "success");
        await this.refreshAll();
        if (this.operationLogVisible) {
          await this.loadOperationLog();
        }
      } else {
        this.toast(result.message || "请先撤销更新的操作", "warning");
      }
    },
    async setCurrentReviewStatus(status, options = {}) {
      if (!this.numericCurrentClusterId) {
        return;
      }
      if (!options.quiet) {
        const label = status === "confirmed" ? "确认这个人物" : "恢复为待确认";
        if (!window.confirm(`确认${label}？这会写入本地数据库，并可能提示私人模型索引需要更新。`)) {
          return;
        }
      }
      const result = await this.api(`/api/clusters/${this.numericCurrentClusterId}/review-status`, {
        method: "POST",
        body: JSON.stringify({ status }),
      });
      if (!options.quiet) {
        this.toast(status === "confirmed" ? "人物已确认" : "已恢复为待确认", "success");
      }
      if (options.refresh !== false) {
        await this.refreshAll();
        if (this.reviewQueueActive) {
          await this.loadReviewQueue(this.reviewQueueKind);
        }
      }
      return result;
    },
    async renameCurrent() {
      if (!this.numericCurrentClusterId) {
        return;
      }
      this.renameName = this.currentCluster?.name || "";
      this.mergeTargetId = "";
      this.renameDialogVisible = true;
      await this.loadPersonOptions("");
    },
    async submitRename() {
      const sourceId = this.numericCurrentClusterId;
      if (!sourceId) {
        return;
      }
      if (this.mergeTargetId) {
        const targetId = Number(this.mergeTargetId);
        const target = this.renameOptions.find((item) => Number(item.id) === targetId);
        await this.mergeCurrentIntoCluster(targetId, target?.name || "");
        return;
      }
      const name = String(this.renameName || "").trim();
      if (!name) {
        this.toast("请输入新名称，或选择要归属的人物", "warning");
        return;
      }
      if (name === (this.currentCluster?.name || "")) {
        this.renameDialogVisible = false;
        return;
      }
      this.renameBusy = true;
      try {
        await this.api(`/api/clusters/${sourceId}/rename`, {
          method: "POST",
          body: JSON.stringify({ name }),
        });
        this.renameDialogVisible = false;
        this.toast("人物已重命名", "success");
        await this.refreshAll();
        await this.loadPersonOptions("");
      } catch (error) {
        const conflict = this.nameConflictFrom(error);
        if (!conflict) {
          this.toast(`重命名失败：${error.message}`, "error");
          return;
        }
        const label = conflict.existing_name || name;
        if (window.confirm(`「${label}」已经是另一个人物的名称。\n\n要把「${this.currentCluster?.name || "当前人物"}」的 ${this.formatNumber(this.currentCluster?.face_count || 0)} 张人脸合并到「${label}」吗？`)) {
          await this.mergeCurrentIntoCluster(conflict.existing_cluster_id, label);
        }
      } finally {
        this.renameBusy = false;
      }
    },
    async backupDatabase() {
      this.safetyBusy = true;
      try {
        const result = await this.api("/api/backup/database", { method: "POST", body: "{}" });
        await this.loadBackups();
        this.toast(`数据库备份完成：${result.name}`, "success");
      } finally {
        this.safetyBusy = false;
      }
    },
    async startFaceModelExportTask(sourceMode = "") {
      const resolvedSourceMode = sourceMode || (this.faceModelReviewDirty ? "database" : "auto");
      const sourceText = resolvedSourceMode === "database"
        ? "使用数据库当前人物标签导出，包含刚完成的合并、移动和复核修正"
        : "优先使用最新训练批次隔离导出，找不到可用训练批次时才使用当前数据库标签";
      const action = this.faceModel?.exists ? "更新私人特征索引" : "生成私人特征索引";
      if (!window.confirm(`确认${action}？${sourceText}。系统会本地生成新模型版本，不会上传或修改原始媒体。`)) {
        return;
      }
      this.faceModelBusy = true;
      try {
        this.task = await this.api("/api/face-model/export", {
          method: "POST",
          body: JSON.stringify({ source_mode: resolvedSourceMode, samples_per_person: 64 }),
        });
        this.pendingFaceModelExportTaskId = this.task?.id || "";
        this.faceModelReviewLastAction = resolvedSourceMode === "database"
          ? "特征索引正在使用当前人物标签更新，完成后请重新生成评估报告。"
          : "特征索引更新任务已开始，完成后请重新生成评估报告。";
        this.toast("\u7279\u5f81\u7d22\u5f15\u66f4\u65b0\u4efb\u52a1\u5df2\u5f00\u59cb\uff0c\u53ef\u5728\u540e\u53f0\u4efb\u52a1\u8fdb\u5ea6\u4e2d\u67e5\u770b\u3002", "success");
      } finally {
        this.faceModelBusy = false;
      }
    },
    async exportFaceModel() {
      return this.startFaceModelExportTask();
    },
    classifierRestorePreviewLine(preview) {
      if (!preview || preview.available === false) {
        return "";
      }
      const current = preview.current_classifier_version || "";
      const recommended = preview.recommended_classifier_version || "";
      if (preview.current_classifier_compatible_after_restore) {
        return `分类器兼容：当前分类器 ${current || "--"} 恢复后仍可用`;
      }
      if (preview.current_classifier_will_be_stale && recommended) {
        return `分类器提示：恢复后当前分类器会过期，可再恢复匹配分类器 ${recommended}`;
      }
      if (preview.current_classifier_will_be_stale) {
        return "分类器提示：恢复后当前分类器会过期，需要重训或恢复匹配分类器";
      }
      if (!preview.current_classifier_exists && recommended) {
        return `分类器提示：可恢复匹配分类器 ${recommended}`;
      }
      return "";
    },
    restoreFaceModelDryRunLines(result) {
      if (!result) {
        return ["预检未返回结果"];
      }
      const lines = [
        `将恢复到 ${result.restored_model_version || this.restoreModelVersion}`,
        `当前版本 ${result.previous_model_version || "--"} 会${result.would_preserve_current_version ? "保留为历史版本" : "没有可保留的当前版本"}`,
        `${this.formatNumber(result.person_count || 0)} 人物 · ${this.formatNumber(result.prototype_count || 0)} prototype`,
      ];
      const sourceIntegrity = result.source_integrity || {};
      const indexHash = sourceIntegrity.index?.sha256 || "";
      const manifestHash = sourceIntegrity.manifest?.sha256 || "";
      if (indexHash || manifestHash) {
        lines.push(`源文件 SHA256 ${this.shortHash(indexHash)} / ${this.shortHash(manifestHash)}`);
      }
      const sourceValidation = result.source_validation || {};
      if (sourceValidation.ok) {
        lines.push("源结构校验 OK");
      } else if (Array.isArray(sourceValidation.errors) && sourceValidation.errors.length) {
        lines.push(`源结构异常：${sourceValidation.errors.slice(0, 3).join("、")}`);
      }
      const state = result.evidence_state || {};
      if (state.label) {
        lines.push(`证据状态：${state.label}`);
      }
      const classifierPreviewLine = this.classifierRestorePreviewLine(result.classifier_restore_preview);
      if (classifierPreviewLine) {
        lines.push(classifierPreviewLine);
      }
      if (result.preserve_version_dir) {
        lines.push(`保留目录：${result.preserve_version_dir}`);
      }
      return lines;
    },
    async restoreFaceModelVersion() {
      if (!this.restoreModelVersion) {
        this.toast("请选择要恢复的模型版本", "warning");
        return;
      }
      if (this.restoreModelVersion === this.faceModel?.model_version) {
        this.toast("当前已经是这个模型版本", "info");
        return;
      }
      this.faceModelBusy = true;
      try {
        await this.loadSelectedFaceModelVersionDetail(this.restoreModelVersion);
        const allowBlockingEvidence = Boolean(this.selectedFaceModelVersionState?.blocking);
        const dryRun = await this.api("/api/face-model/restore-version", {
          method: "POST",
          body: JSON.stringify({
            model_version: this.restoreModelVersion,
            allow_blocking_evidence: allowBlockingEvidence,
            dry_run: true,
          }),
        });
        const confirmText = [
          this.restoreModelVersionConfirmText,
          "",
          "恢复预检：",
          ...this.restoreFaceModelDryRunLines(dryRun).map((line) => `- ${line}`),
        ].join("\n");
        if (!window.confirm(confirmText)) {
          return;
        }
        const result = await this.api("/api/face-model/restore-version", {
          method: "POST",
          body: JSON.stringify({
            model_version: this.restoreModelVersion,
            allow_blocking_evidence: allowBlockingEvidence,
            dry_run: false,
          }),
        });
        this.faceModel = result.status;
        await this.loadFaceModelVersions();
        await this.loadFaceModelEvents();
        await this.loadFaceModelConfusions();
        await this.loadFaceModelReadiness();
        await this.loadFaceModelQualityPlan();
        this.toast(`已恢复模型版本：${result.restored_model_version}`, "success");
      } catch (error) {
        this.toast(String(error), "error");
      } finally {
        this.faceModelBusy = false;
      }
    },
    async restoreComparisonBaselineVersion() {
      if (!this.canRestoreComparisonBaseline) {
        this.toast("当前比较报告没有可恢复的基线版本", "warning");
        return;
      }
      this.restoreModelVersion = this.evaluationComparisonBaselineVersion;
      await this.restoreFaceModelVersion();
    },
    async exportLightweightClassifier() {
      if (!window.confirm(`确认训练 ${this.classifierType} 轻量分类器？它只使用本地 512 维 embedding，结果写入 data/face_model，不会训练图片神经网络或上传数据。`)) {
        return;
      }
      this.classifierBusy = true;
      try {
        this.task = await this.api("/api/face-model/classifier/export", {
          method: "POST",
          body: JSON.stringify({ samples_per_person: 128, min_samples_per_person: 2, classifier_type: this.classifierType }),
        });
        this.pendingClassifierTaskId = this.task?.id || "";
        this.toast("轻量分类器训练已开始", "success");
      } catch (error) {
        this.toast(String(error), "error");
      } finally {
        this.classifierBusy = false;
      }
    },
    async restoreSelectedClassifierVersion() {
      if (!this.restoreClassifierVersion) {
        this.toast("请选择要恢复的分类器版本", "warning");
        return;
      }
      if (this.restoreClassifierVersion === this.faceModel?.classifier?.classifier_version) {
        this.toast("当前已经是这个分类器版本", "info");
        return;
      }
      this.classifierBusy = true;
      try {
        const allowIncompatible = !this.selectedClassifierVersionDetail?.usable;
        const dryRun = await this.api("/api/face-model/classifier/restore-version", {
          method: "POST",
          body: JSON.stringify({
            classifier_version: this.restoreClassifierVersion,
            allow_incompatible_face_index: allowIncompatible,
            dry_run: true,
          }),
        });
        const confirmText = [
          this.restoreClassifierVersionConfirmText,
          "",
          "恢复预检：",
          ...this.restoreClassifierDryRunLines(dryRun).map((line) => `- ${line}`),
        ].join("\n");
        if (!window.confirm(confirmText)) {
          return;
        }
        const result = await this.api("/api/face-model/classifier/restore-version", {
          method: "POST",
          body: JSON.stringify({
            classifier_version: this.restoreClassifierVersion,
            allow_incompatible_face_index: allowIncompatible,
            dry_run: false,
          }),
        });
        this.faceModel = result.status;
        await this.loadFaceModelReadiness();
        await this.loadFaceModelQualityPlan();
        await this.loadClassifierVersions();
        await this.loadClassifierEvents();
        this.toast(`已恢复分类器版本：${result.restored_classifier_version}`, "success");
      } catch (error) {
        this.toast(String(error), "error");
      } finally {
        this.classifierBusy = false;
      }
    },
    exportConfig() {
      window.open("/api/export/config", "_blank");
    },
    openVideoFrame(item) {
      if (item?.frame_url) {
        window.open(item.frame_url, "_blank");
      }
    },
    async exportOperations() {
      const result = await this.api("/api/export/operations?limit=500");
      const blob = new Blob([JSON.stringify(result, null, 2)], { type: "application/json" });
      const link = document.createElement("a");
      link.href = URL.createObjectURL(blob);
      link.download = "FaceAlbumManager-operations.json";
      link.click();
      URL.revokeObjectURL(link.href);
    },
    async openOperationLog() {
      await this.loadOperationLog();
      this.operationLogVisible = true;
    },
    async openTaskErrors(taskId = this.task?.id || "") {
      await this.loadTaskErrors(taskId);
      this.taskErrorDialogVisible = true;
    },
    saveScroll() {
      if (this.$refs.galleryScroller) {
        storage.set("fam.scrollTop", this.$refs.galleryScroller.scrollTop);
      }
    },
    formatNumber(value) {
      return Number(value || 0).toLocaleString("zh-CN");
    },
    shortHash(value) {
      const text = String(value || "");
      if (!text) {
        return "--";
      }
      return text.length > 12 ? `${text.slice(0, 12)}…` : text;
    },
    formatBytes(value) {
      const bytes = Number(value || 0);
      if (bytes < 1024) {
        return `${bytes} B`;
      }
      const units = ["KB", "MB", "GB", "TB"];
      let current = bytes / 1024;
      for (const unit of units) {
        if (current < 1024) {
          return `${current.toFixed(current >= 100 ? 0 : 1)} ${unit}`;
        }
        current /= 1024;
      }
      return `${current.toFixed(1)} PB`;
    },
    formatPercent(value) {
      if (value === null || value === undefined) {
        return "--";
      }
      return `${Math.round(Number(value) * 100)}%`;
    },
    modelMatchName(match) {
      if (!match?.available) {
        return "";
      }
      return match.name || match.best_name || match.classifier?.best_name || "";
    },
    modelMatchLabel(match) {
      const reasonLabels = {
        face_index_unavailable: "模型索引未就绪",
        embedding_cache_unavailable: "向量缓存未就绪",
        missing_embedding: "缺少向量缓存",
        match_failed: "模型匹配失败",
        matched: "可确认",
        below_threshold: "低于阈值",
        low_margin: "相近人物需核对",
        classifier_conflict: "模型有分歧",
        classifier_only_pending_review: "分类器建议",
      };
      if (!match?.available) {
        return reasonLabels[match?.reason] || "模型未就绪";
      }
      const fusionLabels = {
        prototype_classifier_agree: "双模型一致",
        prototype_classifier_conflict: "模型有分歧",
        classifier_only: "分类器建议",
        both_pending: "待人工确认",
        prototype_only: "prototype 建议",
      };
      const name = this.modelMatchName(match);
      const scoreValue = match.similarity ?? match.classifier?.score;
      const score = scoreValue === null || scoreValue === undefined ? "--" : this.formatPercent(scoreValue);
      const margin = match.margin === null || match.margin === undefined ? "" : ` · margin ${this.formatPercent(match.margin)}`;
      const label = fusionLabels[match.fusion] || reasonLabels[match.reason] || match.reason || "待确认";
      return `${name ? `建议 ${name} · ` : ""}${label} · ${score}${margin}`;
    },
    modelMatchClass(match) {
      if (!match?.available) {
        return "unavailable";
      }
      if (match.fusion === "prototype_classifier_conflict" || match.reason === "classifier_conflict") {
        return "conflict";
      }
      if (match.matched || match.fusion === "prototype_classifier_agree") {
        return "matched";
      }
      return "pending";
    },
    formatSignedPercent(value) {
      if (value === null || value === undefined) {
        return "--";
      }
      const numeric = Number(value);
      if (!Number.isFinite(numeric)) {
        return "--";
      }
      const rounded = Math.round(numeric * 100);
      return `${rounded > 0 ? "+" : ""}${rounded}%`;
    },
    formatSignedNumber(value) {
      if (value === null || value === undefined) {
        return "--";
      }
      const numeric = Number(value);
      if (!Number.isFinite(numeric)) {
        return "--";
      }
      if (numeric === 0) {
        return "0";
      }
      return `${numeric > 0 ? "+" : ""}${this.formatNumber(numeric)}`;
    },
    reportEngineOk(report) {
      const engine = report?.face_engine || {};
      const providers = Array.isArray(engine.providers) ? engine.providers : [];
      return engine.name === "insightface/buffalo_l" && engine.gpu === true && providers.includes("CUDAExecutionProvider");
    },
    reportTrustClass(report) {
      if (!report) {
        return "missing";
      }
      if (!this.reportEngineOk(report)) {
        return "stale";
      }
      const provenance = report.holdout_provenance || {};
      if (report.evaluation_mode === "holdout_manifest" && provenance.strict_holdout) {
        return "current";
      }
      return "missing";
    },
    reportTrustText(report) {
      if (!report) {
        return "无报告";
      }
      if (!this.reportEngineOk(report)) {
        return "引擎异常";
      }
      const provenance = report.holdout_provenance || {};
      if (report.evaluation_mode === "holdout_manifest" && provenance.strict_holdout) {
        return "GPU 严格";
      }
      if (report.evaluation_mode === "holdout_manifest") {
        return "GPU 烟测";
      }
      return "GPU 普通";
    },
    reportEngineLine(report) {
      const engine = report?.face_engine || {};
      if (!engine.name) {
        return "";
      }
      const providers = Array.isArray(engine.providers) ? engine.providers.join(", ") : "";
      const mode = engine.gpu ? "CUDA" : "CPU / fallback";
      return `引擎 ${engine.name} · ${mode}${providers ? ` · ${providers}` : ""}`;
    },
    reportRef(report) {
      return report?.ref || report?.name || "";
    },
    reportLabel(report) {
      const ref = this.reportRef(report);
      if (!ref) {
        return "";
      }
      const provenance = report?.holdout_provenance || {};
      return provenance.strict_holdout ? `${ref} · 严格` : ref;
    },
    pathName(value) {
      const text = String(value || "").trim();
      if (!text) {
        return "";
      }
      return text.split(/[\\/]/).filter(Boolean).pop() || text;
    },
    normalizeLocalPath(value) {
      return String(value || "").trim().replace(/\\/g, "/").toLowerCase();
    },
    reportHoldoutPath(report) {
      return report?.holdout?.manifest_path || report?.holdout_provenance?.holdout_manifest || "";
    },
    reportHoldoutDetailLine(report) {
      const holdout = report?.holdout || {};
      const config = holdout.config || {};
      const name = this.pathName(this.reportHoldoutPath(report));
      const sourceMax = config.source_max_files ? ` · 源上限 ${this.formatNumber(config.source_max_files)}` : "";
      const namePart = name ? ` · 清单 ${name}` : "";
      return `来源 holdout · ${this.formatNumber(holdout.selected_files || 0)} 文件${sourceMax}${namePart}`;
    },
    reportHoldoutCurrentMismatchLine(report) {
      const reportPath = this.reportHoldoutPath(report);
      const current = this.currentHoldoutReport;
      if (!reportPath || !current) {
        return "";
      }
      const currentPath = current.path || current.name || "";
      const samePath = this.normalizeLocalPath(reportPath) === this.normalizeLocalPath(currentPath);
      const sameName = this.pathName(reportPath) === this.pathName(currentPath);
      if (samePath || sameName) {
        return "";
      }
      return `当前选择 ${this.pathName(currentPath)}，与本报告不同`;
    },
    reportHoldoutProvenanceLine(report) {
      const provenance = report?.holdout_provenance || {};
      if (provenance.strict_holdout) {
        return "可信度 严格 holdout · 已从来源训练排除";
      }
      const labels = {
        post_source_label_runs_present: "来源训练后仍有写标签任务",
        holdout_not_recorded_as_excluded: "未证实 holdout 已从训练排除",
        missing_index_source_run: "模型缺少来源训练记录",
        source_excluded_different_holdout: "模型排除的是另一份 holdout",
      };
      const reason = labels[provenance.reason] || provenance.reason || "非严格 holdout";
      const count = Number(provenance.post_source_label_run_count || 0);
      const suffix = count > 0 ? ` · 后续写标签 ${this.formatNumber(count)} 次` : "";
      return `可信度 烟测 · ${reason}${suffix}`;
    },
    evaluationVerdictText(value) {
      const labels = {
        candidate_better: "候选更好",
        candidate_worse: "候选更差",
        similar: "基本持平",
        mixed: "结果混合",
      };
      return labels[value] || "未知";
    },
    shortModelVersion(value) {
      const text = String(value || "current");
      if (text.length <= 18) {
        return text;
      }
      return `${text.slice(0, 8)}…${text.slice(-6)}`;
    },
    shortRunId(value) {
      const text = String(value || "");
      if (text.length <= 12) {
        return text || "--";
      }
      return `${text.slice(0, 6)}…${text.slice(-4)}`;
    },
    formatEta(seconds) {
      if (!seconds && seconds !== 0) {
        return "--";
      }
      if (seconds < 60) {
        return `${Math.round(seconds)}秒`;
      }
      if (seconds < 3600) {
        return `${Math.round(seconds / 60)}分钟`;
      }
      return `${(seconds / 3600).toFixed(1)}小时`;
    },
    formatSeconds(seconds) {
      const value = Math.max(0, Math.round(Number(seconds || 0)));
      const minutes = Math.floor(value / 60);
      const rest = value % 60;
      return `${minutes}:${String(rest).padStart(2, "0")}`;
    },
    formatTime(value) {
      if (!value) {
        return "--";
      }
      return String(value).replace("T", " ").slice(0, 19);
    },
    formatMtimeNs(value) {
      if (!value) {
        return "--";
      }
      const ms = Number(value) / 1000000;
      if (!Number.isFinite(ms)) {
        return "--";
      }
      return new Date(ms).toLocaleString("zh-CN", { hour12: false });
    },
    imageFor(face) {
      return this.galleryMode === "face" ? face.face_url : face.thumbnail_url;
    },
    overlayFaces(face) {
      const items = Array.isArray(face?.media_faces) && face.media_faces.length ? face.media_faces : [face];
      return items.filter((item) => Array.isArray(item?.bbox) && item.bbox.length >= 4);
    },
    faceOverlayStyle(face, overlayFace = face) {
      const bbox = overlayFace?.bbox || [];
      const sourceWidth = Number(face?.width || 0);
      const sourceHeight = Number(face?.height || 0);
      if (bbox.length < 4 || sourceWidth <= 0 || sourceHeight <= 0) {
        return { display: "none" };
      }
      const aspect = 4 / 3;
      const boxHeight = 1 / aspect;
      const scale = Math.max(1 / sourceWidth, boxHeight / sourceHeight);
      const scaledWidth = sourceWidth * scale;
      const scaledHeight = sourceHeight * scale;
      const offsetX = (scaledWidth - 1) / 2;
      const offsetY = (scaledHeight - boxHeight) / 2;
      const left = (Number(bbox[0]) * scale - offsetX) * 100;
      const top = ((Number(bbox[1]) * scale - offsetY) / boxHeight) * 100;
      const width = (Math.max(1, Number(bbox[2]) - Number(bbox[0])) * scale) * 100;
      const height = ((Math.max(1, Number(bbox[3]) - Number(bbox[1])) * scale) / boxHeight) * 100;
      return {
        left: `${Math.max(0, Math.min(100, left))}%`,
        top: `${Math.max(0, Math.min(100, top))}%`,
        width: `${Math.max(2, Math.min(100, width))}%`,
        height: `${Math.max(2, Math.min(100, height))}%`,
      };
    },
    openFaceAssign(face, options = {}) {
      this.assignFace = face;
      this.assignFromPendingQueue = Boolean(options.pendingQueue);
      if (this.assignFromPendingQueue) {
        this.pendingFaceCurrentId = String(face?.id || "");
      } else {
        this.pendingFaceReviewActive = false;
        this.pendingFaceCurrentId = "";
        this.pendingFaceReviewDoneIds = [];
      }
      this.assignSuggestion = this.faceAssignSuggestion(face);
      this.assignTarget = face?.cluster_id === null || face?.cluster_id === undefined ? "unclassified" : String(face.cluster_id);
      if (this.assignSuggestion?.autoSelect) {
        this.assignTarget = this.assignSuggestion.target;
      }
      this.assignCreateNew = false;
      this.assignNewName = "";
      this.assignDialogVisible = true;
    },
    async continuePendingFaceReview(previousFaceId) {
      const reviewed = new Set(this.pendingFaceReviewDoneIds.map(String));
      reviewed.add(String(previousFaceId));
      this.pendingFaceReviewDoneIds = Array.from(reviewed);
      await this.loadPendingFaceQueue(this.pendingFaceQueueKind);
      const nextFace = this.pendingFaceQueue.find((face) => !reviewed.has(String(face.id)));
      if (!nextFace) {
        this.pendingFaceReviewActive = false;
        this.pendingFaceCurrentId = "";
        this.assignFromPendingQueue = false;
        this.pendingFaceQueueDialogVisible = true;
        this.toast("当前待确认队列已处理完", "success");
        return;
      }
      this.pendingFaceQueueDialogVisible = false;
      this.openFaceAssign(nextFace, { pendingQueue: true });
    },
    faceAssignSuggestion(face) {
      const match = face?.model_match;
      if (!match?.available) {
        return null;
      }
      const targetId = match.cluster_id ?? match.best_cluster_id ?? match.classifier?.cluster_id ?? match.classifier?.best_cluster_id;
      if (targetId === null || targetId === undefined) {
        return null;
      }
      const cluster = this.clusters.find((item) => String(item.id) === String(targetId));
      if (!cluster) {
        return null;
      }
      const autoSelect = Boolean(match.matched || match.fusion === "prototype_classifier_agree");
      const confidence = match.similarity ?? match.classifier?.score;
      const detail = this.modelMatchLabel(match).replace(/^建议 [^·]+ · /, "");
      return {
        target: String(cluster.id),
        name: cluster.name,
        autoSelect,
        label: `${autoSelect ? "已预选" : "模型建议"}：${cluster.name} · ${detail}`,
        confidence,
      };
    },
    applyAssignSuggestion() {
      if (!this.assignSuggestion) {
        return;
      }
      this.assignCreateNew = false;
      this.assignTarget = this.assignSuggestion.target;
    },
    async submitFaceAssign() {
      if (!this.assignFace?.id) {
        return;
      }
      const targetName = this.assignCreateNew
        ? (this.assignNewName.trim() || "自动命名新人物")
        : this.assignTarget === "unclassified"
          ? "未分类"
          : (this.clusters.find((cluster) => String(cluster.id) === String(this.assignTarget))?.name || `人物 ${this.assignTarget}`);
      if (!window.confirm(`确认把这张人脸改到「${targetName}」？操作会写入数据库，可在最近操作中撤销。`)) {
        return;
      }
      const previousFaceId = this.assignFace.id;
      const fromPendingQueue = this.assignFromPendingQueue;
      const continueQueue = fromPendingQueue && this.pendingFaceAutoNext;
      this.assignBusy = true;
      try {
        const payload = {
          face_ids: [this.assignFace.id],
          target_cluster_id: this.assignTarget === "unclassified" ? null : Number(this.assignTarget),
          create_new: this.assignCreateNew,
          new_name: this.assignCreateNew ? (this.assignNewName.trim() || null) : null,
        };
        await this.api("/api/faces/move", {
          method: "POST",
          body: JSON.stringify(payload),
        });
        this.assignDialogVisible = false;
        this.toast("线框人物已更新", "success");
        await this.refreshAll();
        if (continueQueue) {
          await this.continuePendingFaceReview(previousFaceId);
        } else if (fromPendingQueue) {
          this.assignFromPendingQueue = false;
          await this.loadPendingFaceQueue(this.pendingFaceQueueKind);
          this.pendingFaceQueueDialogVisible = true;
        }
      } finally {
        this.assignBusy = false;
      }
    },
    operationLabel(operation) {
      const labels = {
        move_faces: "移动人脸",
        merge_clusters: "合并人物",
        rename_cluster: "重命名",
        set_review_status: "确认状态",
        review_face_confusion: "复核混淆",
      };
      return labels[operation.action] || operation.action;
    },
    operationDescription(operation) {
      if (operation.action === "move_faces") {
        const target = operation.payload?.target_name || operation.target_cluster || "未分类";
        return `${operation.face_ids?.length || 0} 张人脸 → ${target}`;
      }
      if (operation.action === "merge_clusters") {
        return `${operation.face_ids?.length || 0} 张人脸 → 人物 ${operation.target_cluster}`;
      }
      if (operation.action === "rename_cluster") {
        return `${operation.payload?.old_name || "-"} → ${operation.payload?.new_name || "-"}`;
      }
      if (operation.action === "set_review_status") {
        const status = operation.payload?.new?.review_status === "confirmed" ? "已确认" : "待确认";
        return `人物 ${operation.target_cluster} → ${status}`;
      }
      if (operation.action === "review_face_confusion") {
        return `人物 ${operation.source_cluster} ↔ ${operation.target_cluster} → 确认不同人`;
      }
      return operation.time || "";
    },
    toast(message, type = "info") {
      if (window.ElementPlus?.ElMessage) {
        ElementPlus.ElMessage({ message, type, duration: 2200 });
      } else {
        console.log(message);
      }
    },
  },
  template: `
    <div class="app-root">
    <main v-if="!unlocked" class="calculator-shell">
      <section class="calculator">
        <div class="calc-display">{{ calcDisplay }}</div>
        <div class="calc-grid">
          <button
            v-for="key in calcButtons"
            :key="key"
            :class="['calc-button', { equals: key === '=', action: ['C','DEL'].includes(key), op: ['+','-','*','/'].includes(key) }]"
            @click="pressCalc(key)"
          >{{ key }}</button>
        </div>
      </section>
    </main>

    <div v-else class="manager">
      <aside class="sidebar">
        <div class="brand">
          <div>
            <strong>FaceAlbumManager</strong>
            <small>{{ statusLine }}</small>
          </div>
          <span>{{ status?.face_engine?.gpu ? 'GPU' : 'LOCAL' }}</span>
        </div>
        <el-scrollbar class="cluster-scroll">
          <button
            v-for="cluster in clusters"
            :key="cluster.id"
            :data-cluster-id="cluster.id"
            :class="['cluster-item', { active: String(cluster.id) === String(currentClusterId) }]"
            @click="selectCluster(cluster.id)"
          >
            <img v-if="cluster.cover_url" class="cluster-avatar" :src="cluster.cover_url" alt="" loading="lazy" />
            <span v-else class="cluster-avatar placeholder"></span>
            <span class="cluster-name">{{ cluster.name }}</span>
            <span class="cluster-count">
              {{ formatNumber(cluster.face_count) }}
              <small v-if="cluster.review_status === 'confirmed'">已确认</small>
            </span>
          </button>
        </el-scrollbar>
      </aside>

      <section class="main-pane">
        <header class="topbar">
          <div class="path-row">
            <el-input v-model="scanRoot" size="large" placeholder="选择或粘贴要扫描的目录" clearable />
            <el-button size="large" @click="openDirectoryPicker('scanRoot', scanRoot)">选择目录</el-button>
            <el-button size="large" :loading="scanPreflightLoading" @click="loadScanPreflight()">预检</el-button>
            <el-button type="primary" size="large" @click="startScan">扫描</el-button>
            <el-button size="large" @click="startNewOnlyScan">仅新增</el-button>
            <el-button size="large" @click="scanAllLibraries(true)">扫描媒体库</el-button>
            <el-button size="large" @click="startRecluster">重新聚类</el-button>
            <el-button size="large" @click="libraryDialogVisible = true">媒体库</el-button>
          </div>
          <div class="search-row">
            <el-input v-model="search" placeholder="搜索人物、路径、文件名" clearable @keyup.enter="runSearch" @clear="runSearch" />
            <el-segmented v-model="galleryMode" :options="[{label:'人脸', value:'face'}, {label:'照片', value:'media'}]" />
            <el-button @click="runSearch">搜索</el-button>
            <el-button @click="refreshAll">刷新</el-button>
            <el-button type="warning" plain :disabled="!faceModel?.exists" @click="openFaceModelConfusionDialog">{{ faceModelConfusionToolbarLabel }}</el-button>
          </div>
          <div class="status-strip">
            <span>{{ statusLine }}</span>
            <span>上次扫描 {{ formatTime(status?.last_scan_at) }}</span>
            <span>当前 {{ currentCluster?.name || '-' }} · {{ formatNumber(total) }} 张人脸</span>
            <span v-if="scanPreflight">{{ scanPreflightLine }}</span>
          </div>
        </header>

        <div class="content-row">
        <main class="workspace">
          <section class="workbench">
            <button @click="selectWorkbench('pendingFaces')">
              <b>{{ formatNumber(workbench?.pending_faces) }}</b>
              <span>待确认人脸</span>
            </button>
            <button @click="selectWorkbench('unclassified')">
              <b>{{ formatNumber(workbench?.unclassified) }}</b>
              <span>未分类</span>
            </button>
            <button @click="selectWorkbench('low')">
              <b>{{ formatNumber(workbench?.low_confidence_people) }}</b>
              <span>低置信人物</span>
            </button>
            <button @click="selectWorkbench('high')">
              <b>{{ formatNumber(workbench?.high_confidence_people) }}</b>
              <span>高置信人物</span>
            </button>
            <button @click="selectWorkbench('mixed')">
              <b>{{ formatNumber(workbench?.suspected_mixed_clusters) }}</b>
              <span>疑似混入</span>
            </button>
            <button @click="selectWorkbench('confirmed')">
              <b>{{ formatNumber(workbench?.confirmed_people) }}</b>
              <span>已确认人物</span>
            </button>
          </section>

          <section v-if="task" class="progress-band">
            <div class="progress-copy">
              <b>{{ task.state }}</b>
              <span>{{ formatNumber(task.completed) }} / {{ formatNumber(task.total) }}</span>
              <span>{{ (task.speed || 0).toFixed(1) }}/秒</span>
              <span>ETA {{ formatEta(task.eta) }}</span>
              <span>{{ task.message || task.current }}</span>
            </div>
            <el-progress :percentage="Math.min(100, Math.round(task.percent || 0))" :stroke-width="10" />
            <div class="task-actions">
              <el-button size="small" :disabled="!taskHasErrors" @click="openTaskErrors(task.id)">查看错误 {{ formatNumber(task.errors) }}</el-button>
              <el-button size="small" :disabled="!['queued','running'].includes(task.state)" @click="taskAction('pause')">暂停</el-button>
              <el-button size="small" :disabled="task.state !== 'paused'" @click="taskAction('resume')">继续</el-button>
              <el-button size="small" :disabled="['completed','failed','cancelled'].includes(task.state)" @click="taskAction('cancel')">取消</el-button>
              <el-button size="small" :disabled="!['failed','cancelled'].includes(task.state)" @click="taskAction('retry')">重试</el-button>
            </div>
          </section>

          <section class="batch-toolbar">
            <span>{{ selectedCount }} 已选</span>
            <el-select v-model="moveTarget" class="move-select" size="small" filterable>
              <el-option label="未分类" value="unclassified" />
              <el-option v-for="cluster in clusters.filter(c => c.id !== 'unclassified')" :key="cluster.id" :label="cluster.name" :value="String(cluster.id)" />
            </el-select>
            <el-button size="small" :disabled="!canMove" @click="moveSelected()">移动</el-button>
            <el-button size="small" :disabled="!canMove" @click="moveSelected('unclassified')">移出</el-button>
            <el-button size="small" :disabled="!canMove" @click="createPersonFromSelection">拆分为新人物</el-button>
            <span class="toolbar-separator"></span>
            <el-select
              v-model="mergeTargetId"
              class="move-select"
              size="small"
              placeholder="合并到"
              filterable
              remote
              clearable
              :remote-method="loadPersonOptions"
              :loading="renameOptionsLoading"
              @visible-change="onPersonPickerOpen"
            >
              <el-option v-for="cluster in mergePickerOptions" :key="cluster.id" :label="cluster.name" :value="String(cluster.id)" />
            </el-select>
            <el-button size="small" :disabled="!numericCurrentClusterId || !mergeTargetId" @click="mergeCurrentIntoTarget">合并人物</el-button>
            <el-button size="small" @click="undoLast">撤销</el-button>
          </section>

          <div ref="galleryScroller" class="gallery-scroller">
            <div
              ref="gallery"
              :class="['gallery', galleryMode === 'face' ? 'face-mode' : 'media-mode']"
              @mousedown="startBox"
              @mousemove="moveBox"
              @mouseup="endBox"
              @mouseleave="endBox"
            >
              <div v-if="!loading && faces.length === 0" class="empty-state">暂无人脸</div>
              <article
                v-for="(face, index) in faces"
                :key="face.id"
                :data-face-id="face.id"
                :class="['face-card', { selected: selectedIds.includes(face.id) }]"
                @click.stop="toggleFace($event, index, face)"
              >
                <div class="thumb-wrap">
                  <img :src="imageFor(face)" :alt="face.filename" loading="lazy" />
                  <span v-if="face.media_type === 'video'" class="video-pill">视频 {{ Math.round(face.frame_ts || 0) }}s</span>
                  <div
                    v-for="outline in galleryMode === 'media' ? overlayFaces(face) : []"
                    :key="outline.id"
                    :class="['face-outline', { current: outline.id === face.id }]"
                    :style="faceOverlayStyle(face, outline)"
                  >
                    <button class="face-outline-label" @click.stop="openFaceAssign({ ...face, ...outline })">
                      {{ outline.cluster_name || '未分类' }}
                    </button>
                  </div>
                </div>
                <div class="face-meta">
                  <b :title="face.filename">{{ face.filename }}</b>
                  <span>{{ formatPercent(face.quality_score) }}</span>
                </div>
              </article>
              <div v-if="selectionBox" class="selection-box" :style="{
                left: selectionBox.left + 'px',
                top: selectionBox.top + 'px',
                width: selectionBox.width + 'px',
                height: selectionBox.height + 'px'
              }"></div>
            </div>
          </div>

          <footer class="pager">
            <el-button :disabled="page <= 1" @click="changePage(page - 1)">上一页</el-button>
            <span>{{ page }} / {{ totalPages }}</span>
            <el-button :disabled="page >= totalPages" @click="changePage(page + 1)">下一页</el-button>
          </footer>
        </main>

      <aside class="details">
        <section class="detail-panel">
          <div class="detail-title">
            <h2>{{ currentCluster?.name || '未分类' }}</h2>
            <button v-if="numericCurrentClusterId" class="text-action" @click="renameCurrent">重命名</button>
          </div>
          <div v-if="numericCurrentClusterId && reviewQueueActive" class="review-session">
            <span>{{ reviewQueueTitle }} · {{ reviewQueueProgress }}</span>
            <div class="review-session-actions">
              <el-button size="small" @click="navigateReviewQueue(-1)">上一位</el-button>
              <el-button size="small" @click="openCurrentReviewQueue">队列</el-button>
              <el-button size="small" @click="navigateReviewQueue(1)">下一位</el-button>
            </div>
          </div>
          <div v-if="numericCurrentClusterId" class="review-row">
            <span :class="['review-badge', isCurrentConfirmed ? 'confirmed' : 'pending']">
              {{ isCurrentConfirmed ? '已确认' : '待确认' }}
            </span>
            <el-button
              size="small"
              :type="isCurrentConfirmed ? 'default' : 'primary'"
              @click="setCurrentReviewStatus(isCurrentConfirmed ? 'pending' : 'confirmed')"
            >
              {{ isCurrentConfirmed ? '取消确认' : '确认人物' }}
            </el-button>
            <el-button
              v-if="reviewQueueActive && !isCurrentConfirmed"
              size="small"
              type="success"
              @click="confirmAndNextReview"
            >
              确认并下一位
            </el-button>
          </div>
          <dl>
            <dt>照片</dt><dd>{{ formatNumber(currentCluster?.image_count) }}</dd>
            <dt>视频</dt><dd>{{ formatNumber(currentCluster?.video_count) }}</dd>
            <dt>人脸</dt><dd>{{ formatNumber(currentCluster?.face_count) }}</dd>
            <dt>确认时间</dt><dd>{{ formatTime(currentCluster?.confirmed_at) }}</dd>
            <dt>首次出现</dt><dd>{{ formatMtimeNs(clusterDetail?.summary?.first_mtime_ns) }}</dd>
            <dt>最近出现</dt><dd>{{ formatMtimeNs(clusterDetail?.summary?.last_mtime_ns) }}</dd>
            <dt>平均质量</dt><dd>{{ formatPercent(currentCluster?.avg_quality) }}</dd>
            <dt>引擎</dt><dd>{{ status?.face_engine?.name || '-' }}</dd>
            <dt>CUDA</dt><dd>{{ status?.face_engine?.gpu ? '可用' : '未启用' }}</dd>
          </dl>

          <h3>相似人物建议</h3>
          <ul v-loading="similarLoading" class="mini-list similar-list">
            <li v-for="cluster in similarClusters" :key="cluster.id">
              <img v-if="cluster.cover_url" :src="cluster.cover_url" alt="" loading="lazy" />
              <span v-else class="cluster-avatar placeholder"></span>
              <span :title="cluster.name">
                <b>{{ cluster.name }}</b>
                <small>{{ formatNumber(cluster.face_count) }} 人脸 · 相似度 {{ formatPercent(cluster.similarity) }}</small>
              </span>
              <button class="inline-link" @click="mergeCurrentIntoSuggested(cluster)">合并</button>
            </li>
            <li v-if="!similarLoading && numericCurrentClusterId && similarClusters.length === 0">
              <span>暂无高相似候选</span>
              <b></b>
            </li>
          </ul>

          <h3>目录分布</h3>
          <ul class="mini-list">
            <li v-for="item in clusterDetail?.directories || []" :key="item.path">
              <span :title="item.path">{{ item.path }}</span>
              <b>{{ item.face_count }}</b>
            </li>
          </ul>

          <h3>视频出现</h3>
          <ul class="mini-list video-list">
            <li v-for="item in clusterDetail?.videos || []" :key="item.path" class="clickable" @click="openVideoFrame(item)">
              <img v-if="item.frame_url" :src="item.frame_url" alt="" loading="lazy" />
              <span :title="item.path">{{ item.filename }} · {{ formatSeconds(item.first_ts) }}</span>
              <b>{{ item.face_count }}</b>
            </li>
          </ul>

          <h3>最近操作</h3>
          <ul class="mini-list ops">
            <li v-for="operation in operations" :key="operation.id">
              <span>{{ operationLabel(operation) }}</span>
              <button
                v-if="!operation.undone_at && operation.id === latestUndoableId"
                class="inline-link"
                @click="undoOperation(operation)"
              >撤销</button>
              <b v-else>{{ operation.undone_at ? '已撤销' : '' }}</b>
            </li>
          </ul>

          <h3>数据安全</h3>
          <div class="safety-actions">
            <el-button size="small" :loading="safetyBusy" @click="backupDatabase">备份数据库</el-button>
            <el-button size="small" :loading="faceModelBusy" @click="startFaceModelExportTask">{{ faceModelActionText }}</el-button>
            <el-select v-model="restoreModelVersion" size="small" class="compact-select" placeholder="历史版本" filterable>
              <el-option
                v-for="version in faceModelVersions"
                :key="version.model_version"
                :label="version.model_version === faceModel?.model_version ? version.model_version + '（当前）' : version.model_version"
                :value="version.model_version"
              />
            </el-select>
            <el-button size="small" :disabled="!restoreModelVersion || restoreModelVersion === faceModel?.model_version" :loading="faceModelBusy" @click="restoreFaceModelVersion">恢复版本</el-button>
            <el-select v-model="classifierType" size="small" class="compact-select" filterable>
              <el-option label="SGD Logistic" value="sgd-logistic" />
              <el-option label="Logistic" value="logistic-regression" />
              <el-option label="Linear SVM" value="linear-svm" />
              <el-option label="KNN" value="knn" />
            </el-select>
            <el-select v-model="restoreClassifierVersion" size="small" class="compact-select wide" placeholder="分类器版本" filterable>
              <el-option
                v-for="version in classifierVersions"
                :key="version.classifier_version"
                :label="version.classifier_version === faceModel?.classifier?.classifier_version ? version.classifier_version + '（当前）' : version.classifier_version"
                :value="version.classifier_version"
              />
            </el-select>
            <el-button size="small" :disabled="!restoreClassifierVersion || restoreClassifierVersion === faceModel?.classifier?.classifier_version" :loading="classifierBusy" @click="restoreSelectedClassifierVersion">恢复分类器</el-button>
            <el-button size="small" :loading="classifierBusy" @click="exportLightweightClassifier">训练分类器</el-button>
            <el-button size="small" @click="openOperationLog">查看日志</el-button>
            <el-button size="small" @click="openTaskErrors('')">错误中心</el-button>
            <el-button size="small" @click="exportConfig">导出配置</el-button>
            <el-button size="small" @click="exportOperations">导出日志</el-button>
          </div>
          <section v-if="restoreClassifierVersion" class="version-evidence-panel">
            <header>
              <span>
                <b>分类器版本证据</b>
                <small>{{ restoreClassifierVersion }}</small>
              </span>
              <em :class="['model-state-badge', selectedClassifierVersionStateClass]">
                {{ selectedClassifierVersionStateText }}
              </em>
            </header>
            <small v-for="line in selectedClassifierVersionLines" :key="'classifier-version-' + line">{{ line }}</small>
          </section>
          <section class="version-evidence-panel">
            <header>
              <span>
                <b>分类器流水账</b>
                <small>{{ formatNumber(classifierEvents.length) }} 条</small>
              </span>
              <el-button size="small" @click="loadClassifierEvents">刷新</el-button>
            </header>
            <small v-if="!classifierEvents.length">暂无分类器版本操作记录</small>
            <small v-for="line in classifierEventLines" :key="'classifier-event-' + line">{{ line }}</small>
          </section>
          <section v-if="restoreModelVersion" class="version-evidence-panel">
            <header>
              <span>
                <b>历史版本证据</b>
                <small>{{ restoreModelVersion }}</small>
              </span>
              <em :class="['model-state-badge', selectedFaceModelVersionStateClass]">
                {{ selectedFaceModelVersionStateText }}
              </em>
            </header>
            <small v-for="line in selectedFaceModelVersionLines" :key="'version-evidence-' + line">{{ line }}</small>
          </section>
          <div ref="trainingControl" class="training-control">
            <div class="training-path">
              <el-input v-model="trainingRoot" size="small" placeholder="已整理人物文件夹根目录" clearable />
              <el-button size="small" @click="openDirectoryPicker('trainingRoot', trainingRoot)">浏览</el-button>
            </div>
            <div class="training-options">
              <el-select v-model="trainingAssignMode" size="small" filterable>
                <el-option label="主脸聚类" value="dominant" />
                <el-option label="每文件最佳" value="top-per-media" />
                <el-option label="全部人脸" value="all" />
                <el-option label="只登记待确认" value="manual-confirmed" />
              </el-select>
              <el-input v-model="trainingMaxFiles" size="small" placeholder="上限，可空" clearable />
              <el-checkbox v-model="trainingSafeMode" size="small">安全烟测</el-checkbox>
            </div>
            <div class="training-actions">
              <el-button size="small" :loading="trainingPreflightBusy" @click="loadTrainingPreflight(true)">预检</el-button>
              <el-button size="small" type="primary" :loading="trainingBusy" @click="startLabeledTraining">训练人物模型</el-button>
              <el-button size="small" :disabled="!trainingCanPause" :loading="trainingBusy" @click="trainingRunAction('pause')">暂停</el-button>
              <el-button size="small" :disabled="!trainingCanResume" :loading="trainingBusy" @click="trainingRunAction('resume')">继续</el-button>
              <el-button size="small" :disabled="!trainingCanCancel" :loading="trainingBusy" @click="trainingRunAction('cancel')">取消</el-button>
            </div>
            <small class="model-stale-reason">{{ trainingPreflightSummary }}</small>
            <small v-if="trainingPreflightSamplingSummary" class="model-stale-reason">{{ trainingPreflightSamplingSummary }}</small>
            <div v-if="trainingPreflightSelectedLabels.length" class="training-sampling-labels">
              <span
                v-for="label in trainingPreflightSelectedLabels"
                :key="'training-sample-label-' + label"
                class="training-sampling-chip"
              >{{ label }}</span>
              <small v-if="trainingPreflightHiddenLabelCount">+{{ formatNumber(trainingPreflightHiddenLabelCount) }}</small>
            </div>
            <small class="model-stale-reason">{{ trainingHoldoutSummary }}</small>
            <el-progress :percentage="trainingProgressPercent" :show-text="false" />
          </div>
          <div class="training-control">
            <div class="training-path">
              <el-input v-model="evaluationRoot" size="small" placeholder="评估人物文件夹根目录" clearable />
              <el-button size="small" @click="openDirectoryPicker('evaluationRoot', evaluationRoot)">浏览</el-button>
            </div>
            <div class="training-options">
              <el-select v-model="holdoutManifest" size="small" placeholder="holdout 清单" filterable clearable>
                <el-option
                  v-for="item in holdoutReports"
                  :key="'holdout-' + item.name"
                  :label="item.name + ' · ' + formatNumber(item.selected_files || 0) + '文件 · ' + formatNumber(item.selected_label_count ?? item.label_count ?? 0) + '人物' + (item.source_max_files ? ' · 源' + formatNumber(item.source_max_files) : '')"
                  :value="item.path"
                />
              </el-select>
              <el-input v-model="holdoutSourceMaxFiles" size="small" placeholder="源上限，可空" clearable />
              <el-input v-model="holdoutRatio" size="small" placeholder="比例 0.1" clearable />
              <el-input v-model="holdoutPerPerson" size="small" placeholder="每人 2" clearable />
              <el-button size="small" :loading="holdoutBusy" @click="createHoldoutManifest">生成 holdout</el-button>
            </div>
            <small class="model-stale-reason">{{ holdoutSummary }}</small>
            <div class="training-options">
              <el-input v-model="evaluationMaxFiles" size="small" placeholder="评估上限，可空" clearable />
              <el-select v-model="evaluationModelVersion" size="small" placeholder="评估模型" filterable>
                <el-option label="当前模型" value="current" />
                <el-option
                  v-for="version in faceModelVersions"
                  :key="'eval-model-' + version.model_version"
                  :label="version.model_version === faceModel?.model_version ? version.model_version + '（当前）' : version.model_version"
                  :value="version.model_version"
                />
              </el-select>
              <el-button size="small" type="primary" :loading="evaluationBusy" @click="startEvaluationReport">生成评估报告</el-button>
              <el-button size="small" :loading="calibrationBusy" @click="startCalibrationReport">校准阈值</el-button>
            </div>
          </div>
          <div class="training-control">
            <div class="training-options">
              <el-select v-model="evaluationBaseline" size="small" placeholder="基线报告" filterable>
                <el-option v-for="report in evaluationReports" :key="'base-' + reportRef(report)" :label="reportLabel(report)" :value="reportRef(report)" />
              </el-select>
              <el-select v-model="evaluationCandidate" size="small" placeholder="候选报告" filterable>
                <el-option v-for="report in evaluationReports" :key="'candidate-' + reportRef(report)" :label="reportLabel(report)" :value="reportRef(report)" />
              </el-select>
            </div>
            <div class="training-actions">
              <el-button size="small" :disabled="evaluationReports.length < 2" :loading="evaluationCompareBusy" @click="compareEvaluationReports">比较报告</el-button>
            </div>
            <small class="model-stale-reason">{{ evaluationComparisonSummary }}</small>
            <section v-if="evaluationComparison" class="comparison-panel">
              <header>
                <span>
                  <b>比较结论</b>
                  <small>{{ evaluationComparisonModelLine }}</small>
                </span>
                <div class="comparison-header-actions">
                  <em :class="['model-state-badge', evaluationComparisonClass]">{{ evaluationVerdictText(evaluationComparison.verdict) }}</em>
                  <el-button
                    v-if="canRestoreComparisonBaseline"
                    size="small"
                    type="warning"
                    plain
                    :loading="faceModelBusy"
                    @click="restoreComparisonBaselineVersion"
                  >恢复基线</el-button>
                </div>
              </header>
              <div class="comparison-metrics">
                <div
                  v-for="metric in evaluationComparisonMetricRows"
                  :key="'compare-metric-' + metric.label"
                  :class="metric.good ? 'good' : 'risk'"
                >
                  <span>{{ metric.label }}</span>
                  <b>{{ metric.value }}</b>
                </div>
              </div>
              <ul v-if="evaluationComparisonActionItems.length" class="comparison-actions">
                <li v-for="item in evaluationComparisonActionItems" :key="'compare-action-' + item.type">
                  <b>{{ item.priority || 'info' }}</b>
                  <span>{{ item.message || item.type }}</span>
                </li>
              </ul>
              <small v-if="evaluationComparison.report_path" class="report-detail-line">{{ evaluationComparison.report_path }}</small>
            </section>
          </div>
          <ul class="mini-list face-model-state">
            <li>
              <div class="state-copy">
                私人模型门禁
                <em :class="['model-state-badge', faceModelReadinessStateClass]">{{ faceModelReadinessStateText }}</em>
                <small>{{ faceModelReadinessSummary }}</small>
                <small v-for="line in faceModelReadinessLines" :key="'readiness-' + line" class="report-detail-line">{{ line }}</small>
                <div class="quality-plan-card">
                  <header>
                    <b>质量计划</b>
                    <em :class="['model-state-badge', faceModelQualityPlanStateClass]">{{ faceModelQualityPlanStateText }}</em>
                    <el-button size="small" text :loading="qualityPlanExportBusy" @click.stop="exportFaceModelQualityPlan">导出计划</el-button>
                    <el-button size="small" text :loading="repairQueueExportBusy" @click.stop="exportFaceModelRepairQueue">导出队列</el-button>
                    <el-button size="small" text :loading="reviewTodoExportBusy" @click.stop="exportFaceModelReviewTodo">Export todo</el-button>
                    <el-button size="small" text :loading="reviewProgressExportBusy" @click.stop="exportFaceModelReviewProgress">Export progress</el-button>
                    <el-button size="small" text :loading="repairQueuePrimaryPreviewBusy" @click.stop="previewFaceModelRepairQueuePrimaryAction">预检下一步</el-button>
                    <el-button size="small" type="warning" plain :loading="repairQueuePrimaryActionBusy" :disabled="faceModelRepairQueuePrimaryRunDisabled" @click.stop="runFaceModelRepairQueuePrimaryAction">{{ faceModelRepairQueuePrimaryRunLabel }}</el-button>
                    <el-button size="small" text :loading="confusionReportBusy" @click.stop="exportFaceModelConfusionReport">导出复核包</el-button>
                    <el-button size="small" text :loading="faceModelQualityPlanBusy" @click.stop="loadFaceModelQualityPlan(true)">刷新</el-button>
                    <el-button size="small" text :loading="classificationGateBusy" @click.stop="loadFaceModelClassificationGate(true)">Classification gate</el-button>
                  </header>
                  <small>{{ faceModelQualityPlanSummary }}</small>
                  <small v-if="faceModelClassificationGateLine" class="report-detail-line">{{ faceModelClassificationGateLine }}</small>
                  <small v-for="line in faceModelQualityGateMetricLines" :key="'quality-gate-metric-' + line" class="report-detail-line">{{ line }}</small>
                  <small v-if="faceModelConfusionReviewConsistencyLine" :class="['report-detail-line', faceModelConfusionReviewConsistencyClass]">{{ faceModelConfusionReviewConsistencyLine }}</small>
                  <small v-for="line in faceModelConfusionReviewConsistencyConflictLines" :key="'review-consistency-' + line" class="report-detail-line confusion-consistency-warning">Consistency · {{ line }}</small>
                  <div v-if="faceModelQualityPlanExportSummary" class="strict-candidate-list quality-snapshot-list">
                    <small class="strict-candidate-summary">{{ faceModelQualityPlanExportSummary }}</small>
                    <div
                      v-for="item in faceModelQualityPlanExportItems"
                      :key="'quality-plan-export-' + item.name"
                      :class="['strict-candidate-row', item.missing_evidence_file_count ? 'blocked' : 'available']"
                    >
                      <b>{{ formatTime(item.generated_at) }}</b>
                      <em>{{ item.label || item.state || '快照' }}</em>
                      <span>{{ faceModelQualityPlanExportLine(item) }}</span>
                      <small v-if="faceModelQualityPlanExportDeltaLine(item)">{{ faceModelQualityPlanExportDeltaLine(item) }}</small>
                      <small>sha {{ shortHash(item.sha256) }}</small>
                      <el-button size="small" text @click.stop="openQualityPlanExport(item)">打开</el-button>
                    </div>
                  </div>
                  <div v-if="faceModelRepairQueueSummary" class="quality-action-list">
                    <small class="strict-candidate-summary">{{ faceModelRepairQueueSummary }}</small>
                    <small v-if="faceModelRepairQueuePrimaryActionLine" class="report-detail-line">{{ faceModelRepairQueuePrimaryActionLine }}</small>
                    <small v-if="faceModelRepairQueuePrimarySafetyLine" class="report-detail-line repair-action-safety">{{ faceModelRepairQueuePrimarySafetyLine }}</small>
                    <div v-if="faceModelReviewTodoSummary" class="quality-review-progress">
                      <small class="report-detail-line">{{ faceModelReviewTodoSummary }}</small>
                      <small v-if="faceModelReviewProgressLine" class="report-detail-line">{{ faceModelReviewProgressLine }}</small>
                      <small v-if="faceModelReviewTodoNextLine" class="report-detail-line">{{ faceModelReviewTodoNextLine }}</small>
                      <small v-if="faceModelReviewTodoSafetyLine" class="report-detail-line repair-action-safety">{{ faceModelReviewTodoSafetyLine }}</small>
                      <small v-for="line in faceModelReviewDecisionWorkflowLines" :key="'review-workflow-' + line" class="report-detail-line">Workflow · {{ line }}</small>
                      <el-button
                        v-if="faceModelReviewTodoReviewUrl || faceModelReviewTodoNextLine"
                        size="small"
                        type="warning"
                        plain
                        :loading="faceModelReviewTodoBusy"
                        @click.stop="openFaceModelReviewTodo"
                      >Open review</el-button>
                      <el-button
                        v-if="faceModelReviewTodoReviewUrl || faceModelReviewTodoNextLine"
                        size="small"
                        plain
                        :loading="nextReviewPackBusy"
                        @click.stop="exportFaceModelNextReviewPack"
                      >Export target pack</el-button>
                      <el-button
                        v-if="faceModelReviewTodoReviewUrl || faceModelReviewTodoNextLine"
                        size="small"
                        plain
                        :loading="nextReviewKitBusy"
                        @click.stop="exportFaceModelNextReviewKit()"
                      >Decision kit</el-button>
                      <el-button
                        v-if="faceModelReviewTodoReviewUrl || faceModelReviewTodoNextLine"
                        size="small"
                        plain
                        :loading="nextReviewKitBusy"
                        title="Prefill same-canonical rows as same_person in the local decision file."
                        @click.stop="exportFaceModelNextReviewKit('same-canonical')"
                      >Suggested kit</el-button>
                      <div v-if="faceModelReviewTodoExportSummary" class="strict-candidate-list quality-snapshot-list">
                        <small class="strict-candidate-summary">{{ faceModelReviewTodoExportSummary }}</small>
                        <div
                          v-for="item in faceModelReviewTodoExportItems"
                          :key="'review-todo-export-' + item.name"
                          class="strict-candidate-row available"
                        >
                          <b>{{ formatTime(item.generated_at) }}</b>
                          <em>{{ item.current_step || item.state || 'snapshot' }}</em>
                          <span>{{ item.next_review_label || item.review_url || '-' }}</span>
                          <small v-if="faceModelReviewTodoExportDeltaLine(item)">{{ faceModelReviewTodoExportDeltaLine(item) }}</small>
                          <small>sha {{ shortHash(item.sha256) }}</small>
                          <el-button size="small" text @click.stop="openQualityPlanExport(item)">Open</el-button>
                        </div>
                      </div>
                      <div v-if="faceModelReviewProgressExportSummary" class="strict-candidate-list quality-snapshot-list">
                        <small class="strict-candidate-summary">{{ faceModelReviewProgressExportSummary }}</small>
                        <div
                          v-for="item in faceModelReviewProgressExportItems"
                          :key="'review-progress-export-' + item.name"
                          class="strict-candidate-row available"
                        >
                          <b>{{ formatTime(item.generated_at) }}</b>
                          <em>{{ item.current_step || item.state || 'snapshot' }}</em>
                          <span>{{ item.current_model_review_total || 0 }} reviewed / {{ item.next_review_label || '-' }}</span>
                          <small v-if="faceModelReviewProgressExportDeltaLine(item)">{{ faceModelReviewProgressExportDeltaLine(item) }}</small>
                          <small>sha {{ shortHash(item.sha256) }}</small>
                          <el-button size="small" text @click.stop="openQualityPlanExport(item)">Open</el-button>
                        </div>
                      </div>
                      <div v-if="faceModelConfusionReportExportSummary" class="strict-candidate-list quality-snapshot-list">
                        <small class="strict-candidate-summary">{{ faceModelConfusionReportExportSummary }}</small>
                        <div
                          v-for="item in faceModelConfusionReportExportItems"
                          :key="'confusion-report-export-' + item.name"
                          class="strict-candidate-row available"
                        >
                          <b>{{ formatTime(item.created_at || item.mtime) }}</b>
                          <em>{{ item.target_requested ? 'focused' : 'full' }}</em>
                          <span>{{ faceModelConfusionReportExportLine(item) }}</span>
                          <small v-if="faceModelConfusionReportExportDeltaLine(item)">{{ faceModelConfusionReportExportDeltaLine(item) }}</small>
                          <small>sha {{ shortHash(item.sha256) }}</small>
                          <el-button size="small" text @click.stop="openQualityPlanExport(item)">Open</el-button>
                          <el-button size="small" text :loading="confusionDecisionTemplateBusy" @click.stop="createFaceModelConfusionDecisionTemplate(item)">Decision JSON</el-button>
                        </div>
                      </div>
                      <div v-if="faceModelConfusionDecisionExportSummary" class="strict-candidate-list quality-snapshot-list">
                        <small class="strict-candidate-summary">{{ faceModelConfusionDecisionExportSummary }}</small>
                        <div
                          v-if="faceModelConfusionDecisionApplyCandidate"
                          class="strict-candidate-row available"
                        >
                          <b>Candidate</b>
                          <em>{{ faceModelConfusionDecisionApplyCandidate.requires_confirmation ? 'confirm' : 'ready' }}</em>
                          <span>{{ faceModelConfusionDecisionApplyCandidateLine }}</span>
                          <small>{{ faceModelConfusionDecisionApplyCandidate.message || 'dry-run clean' }}</small>
                          <el-button size="small" text @click.stop="openQualityPlanExport(faceModelConfusionDecisionApplyCandidate)">Open</el-button>
                          <el-button size="small" text :loading="confusionDecisionApplyBusy" @click.stop="previewFaceModelConfusionDecisionApply(faceModelConfusionDecisionApplyCandidate)">Dry run</el-button>
                          <el-button
                            size="small"
                            type="warning"
                            plain
                            :loading="confusionDecisionApplyBusy"
                            :disabled="faceModelConfusionDecisionApplyCandidate.apply_blocked"
                            @click.stop="applyFaceModelConfusionDecisionExport(faceModelConfusionDecisionApplyCandidate, { dryRun: false })"
                          >Apply</el-button>
                          <small v-if="faceModelConfusionDecisionApplyPreviewLine">{{ faceModelConfusionDecisionApplyPreviewLine }}</small>
                        </div>
                        <div
                          v-for="item in faceModelConfusionDecisionExportItems"
                          :key="'confusion-decision-export-' + item.name"
                          :class="['strict-candidate-row', item.apply_blocked ? 'stale' : 'available']"
                        >
                          <b>{{ formatTime(item.updated_at || item.created_at || item.mtime) }}</b>
                          <em>{{ item.apply_blocked ? 'blocked' : item.requires_confirmation ? 'confirm' : item.preview_ok ? 'ready' : 'review' }}</em>
                          <span>{{ faceModelConfusionDecisionExportLine(item) }}</span>
                          <small v-if="faceModelConfusionDecisionExportDetailLine(item)">{{ faceModelConfusionDecisionExportDetailLine(item) }}</small>
                          <small>sha {{ shortHash(item.sha256) }}</small>
                          <el-button size="small" text @click.stop="openQualityPlanExport(item)">Open</el-button>
                        </div>
                      </div>
                      <small v-for="line in faceModelReviewTodoChecklistLines" :key="'review-todo-' + line" class="report-detail-line">Todo · {{ line }}</small>
                    </div>
                    <button
                      v-for="item in faceModelRepairQueueItems"
                      :key="'repair-queue-' + item.code"
                      type="button"
                      :class="['quality-action', item.priority || 'medium', item.state || 'queued']"
                      :disabled="!faceModelRepairQueueActionLabel(item) || item.state === 'done'"
                      @click.stop="handleFaceModelRepairQueueAction(item)"
                    >
                      <b>{{ item.step }}. {{ item.title }}</b>
                      <em>{{ faceModelRepairQueueStateLabel(item) }}</em>
                      <span>{{ item.detail }}</span>
                    </button>
                  </div>
                  <div v-if="faceModelRepairQueueAliasGroups.length" class="strict-candidate-list repair-alias-list">
                    <small class="strict-candidate-summary">{{ faceModelRepairQueueAliasGroupSummary }}</small>
                    <div
                      v-for="group in faceModelRepairQueueAliasGroups"
                      :key="'repair-alias-group-' + group.canonical"
                      :class="['strict-candidate-row', 'repair-alias-row', faceModelAliasGroupStateClass(group)]"
                    >
                      <b>{{ group.canonical || '标签别名' }}</b>
                      <em>待处理 {{ formatNumber(group.pending_pair_count || 0) }}</em>
                      <div class="repair-alias-members">
                        <span>{{ faceModelAliasGroupMembers(group) }}</span>
                        <div v-if="faceModelRepairQueueAliasGroupCovers(group).length" class="repair-alias-covers">
                          <img
                            v-for="cover in faceModelRepairQueueAliasGroupCovers(group)"
                            :key="'repair-alias-cover-' + group.canonical + '-' + cover.name"
                            :src="cover.url"
                            :alt="cover.name"
                            loading="lazy"
                          />
                        </div>
                      </div>
                      <small>{{ faceModelRepairQueueAliasGroupPairLine(group) }}</small>
                      <small v-if="faceModelRepairQueueAliasGroupEvidenceLine(group)" class="repair-alias-evidence">{{ faceModelRepairQueueAliasGroupEvidenceLine(group) }}</small>
                      <small v-if="faceModelRepairQueueAliasGroupSafetyLine(group)" class="repair-alias-safety">{{ faceModelRepairQueueAliasGroupSafetyLine(group) }}</small>
                      <div class="repair-alias-actions">
                        <el-button
                          size="small"
                          type="warning"
                          plain
                          :disabled="!group.target_cluster_id"
                          @click.stop="openFaceModelConfusionDialog({ clusterId: group.target_cluster_id })"
                        >复核</el-button>
                        <el-button
                          size="small"
                          text
                          :disabled="!group.target_cluster_id"
                          @click.stop="selectCluster(group.target_cluster_id, 'all')"
                        >目标</el-button>
                        <el-button
                          size="small"
                          text
                          :loading="aliasGroupMergePreviewBusy"
                          @click.stop="previewFaceModelAliasGroupMerge(group)"
                        >预检</el-button>
                        <el-button
                          size="small"
                          text
                          :loading="aliasGroupReviewBusy"
                          :disabled="faceModelAliasGroupActionDisabled(group)"
                          @click.stop="reviewFaceModelAliasGroup(group)"
                        >{{ faceModelAliasGroupActionLabel(group) }}</el-button>
                        <el-button
                          size="small"
                          text
                          :loading="aliasGroupMergeBusy"
                          :disabled="faceModelAliasGroupMergeDisabled(group)"
                          @click.stop="mergeFaceModelAliasGroup(group)"
                        >{{ faceModelAliasGroupMergeLabel(group) }}</el-button>
                      </div>
                    </div>
                  </div>
                  <div v-if="faceModelQualityPlanReviewLine" class="quality-review-progress">
                    <small class="report-detail-line">{{ faceModelQualityPlanReviewLine }}</small>
                    <small v-if="faceModelQualityPlanReviewNextLine" class="report-detail-line">下一项 · {{ faceModelQualityPlanReviewNextLine }}</small>
                    <small v-if="faceModelQualityPlanReviewNextContextLine" class="report-detail-line">{{ faceModelQualityPlanReviewNextContextLine }}</small>
                    <el-button size="small" type="warning" plain @click.stop="openQualityPlanNextConfusion">打开下一组</el-button>
                  </div>
                  <div v-if="faceModelQualityPlanAliasGroups.length" class="strict-candidate-list">
                    <small class="strict-candidate-summary">{{ faceModelQualityPlanAliasGroupSummary }}</small>
                    <div
                      v-for="group in faceModelQualityPlanAliasGroups"
                      :key="'quality-alias-group-' + group.canonical"
                      :class="['strict-candidate-row', faceModelAliasGroupStateClass(group)]"
                    >
                      <b>{{ group.canonical || '标签别名' }}</b>
                      <em>{{ formatNumber(group.member_count || 0) }} 个标签</em>
                      <span>{{ faceModelAliasGroupMembers(group) }}</span>
                      <small>{{ faceModelAliasGroupEvidence(group) }}</small>
                      <el-button
                        size="small"
                        type="warning"
                        plain
                        :loading="aliasGroupMergePreviewBusy"
                        @click.stop="previewFaceModelAliasGroupMerge(group)"
                      >预检</el-button>
                      <el-button
                        size="small"
                        type="warning"
                        plain
                        :loading="aliasGroupReviewBusy"
                        :disabled="faceModelAliasGroupActionDisabled(group)"
                        @click.stop="reviewFaceModelAliasGroup(group)"
                      >{{ faceModelAliasGroupActionLabel(group) }}</el-button>
                      <el-button
                        size="small"
                        type="warning"
                        plain
                        :loading="aliasGroupMergeBusy"
                        :disabled="faceModelAliasGroupMergeDisabled(group)"
                        @click.stop="mergeFaceModelAliasGroup(group)"
                      >{{ faceModelAliasGroupMergeLabel(group) }}</el-button>
                    </div>
                  </div>
                  <small v-if="faceModelQualityPlanStrictHoldoutLine" class="report-detail-line">{{ faceModelQualityPlanStrictHoldoutLine }}</small>
                  <div v-if="faceModelQualityPlanStrictCandidates.length" class="strict-candidate-list">
                    <small class="strict-candidate-summary">{{ faceModelQualityPlanStrictCandidateSummary }}</small>
                    <div
                      v-for="candidate in faceModelQualityPlanStrictCandidates"
                      :key="'strict-candidate-' + candidate.model_version + '-' + candidate.source"
                      :class="['strict-candidate-row', faceModelQualityPlanStrictCandidateStateClass(candidate)]"
                    >
                      <b>{{ shortModelVersion(candidate.model_version) }}</b>
                      <em>{{ faceModelQualityPlanStrictCandidateSourceLabel(candidate) }}</em>
                      <span>{{ faceModelQualityPlanStrictCandidateMetrics(candidate) }}</span>
                      <small>{{ faceModelQualityPlanStrictCandidateStateText(candidate) }}</small>
                    </div>
                  </div>
                  <div v-if="faceModelQualityPlanActions.length" class="quality-action-list">
                    <button
                      v-for="action in faceModelQualityPlanActions"
                      :key="'quality-action-' + action.code"
                      type="button"
                      :class="['quality-action', action.priority || 'medium']"
                      @click.stop="handleFaceModelQualityPlanAction(action)"
                    >
                      <b>{{ faceModelQualityPlanActionLabel(action) }}</b>
                      <em>{{ faceModelQualityPlanActionStateText(action) }}</em>
                      <span>{{ action.ui || action.detail }}</span>
                    </button>
                  </div>
                  <small v-for="line in faceModelQualityPlanConfusionLines" :key="'quality-confusion-' + line" class="report-detail-line">混淆 · {{ line }}</small>
                  <small v-for="line in faceModelQualityPlanCommands" :key="'quality-command-' + line" class="report-detail-line">命令 · {{ line }}</small>
                </div>
                <div v-if="faceModelRepairPlanItems.length" class="repair-plan">
                  <div
                    v-for="item in faceModelRepairPlanItems"
                    :key="'repair-plan-' + item.code"
                    :class="['repair-plan-item', item.state]"
                  >
                    <b>{{ item.step }}. {{ item.title }}</b>
                    <em>{{ faceModelRepairPlanStateLabel[item.state] || item.state }}</em>
                    <span>{{ item.detail }}</span>
                    <span
                      v-for="line in faceModelRepairPlanEvidenceLines(item)"
                      :key="'repair-plan-evidence-' + item.code + '-' + line"
                      class="repair-plan-evidence"
                    >{{ line }}</span>
                    <div v-if="faceModelRepairPlanActionLabel(item)" class="repair-plan-actions">
                      <el-button
                        size="small"
                        :type="faceModelRepairPlanActionType(item)"
                        @click.stop="handleFaceModelRepairPlanAction(item)"
                      >{{ faceModelRepairPlanActionLabel(item) }}</el-button>
                    </div>
                  </div>
                </div>
              </div>
              <b>
                <el-button
                  v-if="faceModelReadinessPrimaryAction"
                  size="small"
                  @click="handleFaceModelReadinessAction"
                >{{ faceModelReadinessPrimaryAction.label }}</el-button>
                <template v-else>-</template>
              </b>
            </li>
            <li>
              <span :title="faceModel?.manifest_path">
                特征索引
                <em :class="['model-state-badge', faceModelStateClass]">{{ faceModelStateText }}</em>
                <small>{{ faceModelSummary }}</small>
                <small v-if="faceModel?.model_version" class="model-stale-reason">版本 {{ faceModel.model_version }}</small>
                <small v-if="faceModelSourceLine" class="model-stale-reason">{{ faceModelSourceLine }}</small>
                <small v-if="faceModel?.stale_reason" class="model-stale-reason">{{ faceModel.stale_reason }}</small>
              </span>
              <b>{{ faceModel?.exists ? formatTime(faceModel?.created_at) : '-' }}</b>
            </li>
            <li>
              <span>
                版本流水账
                <em class="model-state-badge current">{{ formatNumber(faceModelEvents.length) }}</em>
                <small v-if="!faceModelEvents.length">暂无模型版本操作记录</small>
                <small v-for="line in faceModelEventLines" :key="'face-model-event-' + line" class="report-detail-line">{{ line }}</small>
              </span>
              <b>
                <el-button size="small" @click="loadFaceModelEvents">刷新</el-button>
              </b>
            </li>
            <li>
              <span :title="faceModelConfusionTitle">
                易混淆人物
                <em :class="['model-state-badge', faceModelConfusionStateClass]">{{ faceModelConfusionStateText }}</em>
                <small>{{ faceModelConfusionSummary }}</small>
                <small v-for="line in faceModelConfusionLines" :key="'model-confusion-' + line" class="report-detail-line">{{ line }}</small>
              </span>
              <b>
                <el-button
                  v-if="firstFaceModelConfusionClusterId"
                  size="small"
                  @click="openFaceModelConfusionDialog"
                >复核</el-button>
                <template v-else>-</template>
              </b>
            </li>
            <li>
              <span :title="latestTrainingRun?.current_path || latestTrainingRun?.log_path">
                最近训练
                <em :class="['model-state-badge', trainingRunStateClass]">{{ trainingRunStateText }}</em>
                <small>{{ trainingRunSummary }}</small>
                <small v-if="trainingProgressDetailLine" class="report-detail-line">{{ trainingProgressDetailLine }}</small>
                <small v-for="line in trainingSampleDetailLines" :key="'train-detail-' + line" class="report-detail-line">{{ line }}</small>
                <small v-for="line in trainingEventLines" :key="'train-event-' + line" class="report-detail-line">{{ line }}</small>
                <small v-if="trainingLockLine" class="report-detail-line">{{ trainingLockLine }}</small>
                <small v-for="line in trainingLogTailLines" :key="'train-log-' + line" class="report-detail-line">log · {{ line }}</small>
                <small v-if="latestTrainingRun?.current_label" class="model-stale-reason">{{ latestTrainingRun.current_label }}</small>
              </span>
              <b>{{ latestTrainingRun ? formatTime(latestTrainingRun.updated_at || latestTrainingRun.started_at) : '-' }}</b>
            </li>
            <li>
              <span :title="latestEvaluationReport?.path">
                最近评估
                <em :class="['model-state-badge', evaluationTrustClass]">{{ evaluationTrustText }}</em>
                <small>{{ evaluationSummary }}</small>
                <small v-for="line in evaluationDetailLines" :key="'eval-detail-' + line" class="report-detail-line">{{ line }}</small>
              </span>
              <b>
                <el-button
                  v-if="latestEvaluationReport"
                  size="small"
                  @click="openEvaluationReportDetail(latestEvaluationReport)"
                >详情</el-button>
                <template v-else>-</template>
              </b>
            </li>
            <li>
              <span :title="latestCalibrationReport?.path">
                最近校准
                <em :class="['model-state-badge', calibrationTrustClass]">{{ calibrationTrustText }}</em>
                <small>{{ calibrationSummary }}</small>
                <small v-for="line in calibrationDetailLines" :key="'calib-detail-' + line" class="report-detail-line">{{ line }}</small>
              </span>
              <b>
                <el-button
                  v-if="latestCalibrationReport"
                  size="small"
                  :loading="faceModelBusy"
                  :disabled="!canApplyLatestCalibration"
                  :title="latestCalibrationApplyDisabledReason"
                  @click="applyLatestCalibration"
                >应用</el-button>
                <el-button
                  v-if="latestCalibrationReport"
                  size="small"
                  :loading="faceModelBusy"
                  :disabled="!canExportHardNegativeCandidate"
                  :title="latestHardNegativeCandidateDisabledReason"
                  @click="exportHardNegativeCandidate"
                >候选</el-button>
                <template v-else>-</template>
              </b>
            </li>
          </ul>
          <h3>启动诊断</h3>
          <ul class="mini-list system-diagnostics">
            <li>
              <span :title="systemDiagnostics?.server_info_path">
                本机服务
                <em :class="['model-state-badge', systemDiagnosticsStateClass]">{{ systemDiagnosticsStateText }}</em>
                <small>{{ systemDiagnosticsSummary }}</small>
                <small v-for="line in systemDiagnosticsPortCheckLines" :key="'system-port-check-' + line" class="report-detail-line">端口检测 · {{ line }}</small>
              </span>
              <b>
                <el-button size="small" :loading="systemDiagnosticsBusy" @click="loadSystemDiagnostics(true)">刷新</el-button>
              </b>
            </li>
            <li v-for="port in systemDiagnosticsPortRows" :key="'system-port-' + port.port">
              <span>
                端口 {{ port.port }}
                <small>{{ port.state === 'listening' ? '正在监听' : '空闲' }} · {{ port.connectable ? '可连接' : '不可连接' }}</small>
                <small
                  v-for="listener in port.listeners || []"
                  :key="'system-port-listener-' + port.port + '-' + listener.pid + '-' + listener.local_address"
                  class="report-detail-line"
                >PID {{ listener.pid || '-' }} · {{ listener.process_name || 'unknown' }} · {{ listener.local_address }}</small>
              </span>
              <b>{{ port.listeners?.length ? '监听' : '空闲' }}</b>
            </li>
            <li v-for="line in systemDiagnosticsLogLines" :key="'system-log-' + line">
              <span :title="line">最近日志 <small>{{ line }}</small></span>
              <b>log</b>
            </li>
          </ul>
          <ul class="mini-list backups">
            <li v-for="backup in backups.slice(0, 3)" :key="backup.name">
              <span :title="backup.path">{{ backup.name }}</span>
              <b>{{ formatTime(backup.created_at) }}</b>
            </li>
          </ul>
        </section>
      </aside>
        </div>
      </section>
    </div>

      <el-dialog v-model="renameDialogVisible" title="重命名或归属人物" width="500px">
        <div class="rename-field">
          <label>新名称</label>
          <el-input v-model="renameName" placeholder="输入新名称" clearable @keyup.enter="submitRename" />
        </div>
        <div class="rename-field">
          <label>或归属到已有的人物</label>
          <el-select
            v-model="mergeTargetId"
            filterable
            remote
            clearable
            :remote-method="loadPersonOptions"
            :loading="renameOptionsLoading"
            placeholder="输入关键字搜索已有的人物"
            style="width: 100%"
            @visible-change="onPersonPickerOpen"
          >
            <el-option
              v-for="person in mergePickerOptions"
              :key="person.id"
              :label="person.name + ' · ' + formatNumber(person.face_count) + ' 张'"
              :value="String(person.id)"
            />
          </el-select>
        </div>
        <p style="margin: 10px 0 0; color: #8a8f99; font-size: 12px; line-height: 1.5;">
          选中「归属到」后保存会把当前人物的人脸合并过去；只改「新名称」则仅重命名。
        </p>
        <template #footer>
          <el-button @click="renameDialogVisible = false">取消</el-button>
          <el-button type="primary" :loading="renameBusy" @click="submitRename">保存</el-button>
        </template>
      </el-dialog>

      <el-dialog v-model="assignDialogVisible" title="修改线框人物" width="460px">
        <section class="assign-panel">
          <div class="assign-preview">
            <img v-if="assignFace" :src="assignFace.face_url" :alt="assignFace.filename" />
            <div>
              <b>{{ assignFace?.filename || '-' }}</b>
              <span>{{ assignFace?.cluster_name || '未分类' }}</span>
            </div>
          </div>
          <div v-if="assignSuggestion" class="assign-suggestion">
            <span>{{ assignSuggestion.label }}</span>
            <el-button size="small" @click="applyAssignSuggestion">采用建议</el-button>
          </div>
          <el-checkbox v-model="assignCreateNew">新建人物</el-checkbox>
          <el-input v-if="assignCreateNew" v-model="assignNewName" placeholder="人物名称，留空则自动命名" />
          <el-select v-else v-model="assignTarget" filterable placeholder="选择已有的人物">
            <el-option label="未分类" value="unclassified" />
            <el-option
              v-for="cluster in clusters.filter(c => c.id !== 'unclassified' && c.id !== 'all')"
              :key="cluster.id"
              :label="cluster.name"
              :value="String(cluster.id)"
            />
          </el-select>
        </section>
        <template #footer>
          <el-checkbox v-if="assignFromPendingQueue" v-model="pendingFaceAutoNext">保存后下一张</el-checkbox>
          <el-button v-if="assignFromPendingQueue" @click="stopPendingFaceReview">结束队列</el-button>
          <el-button @click="closeFaceAssign">取消</el-button>
          <el-button type="primary" :loading="assignBusy" @click="submitFaceAssign">保存</el-button>
        </template>
      </el-dialog>

      <el-dialog v-model="wizardVisible" title="开始整理人脸相册" width="560px" :close-on-click-modal="false">
        <div class="wizard">
          <div class="wizard-step">
            <b>1. 选择目录</b>
            <div class="directory-field">
              <el-input v-model="scanRoot" placeholder="选择要扫描的目录" />
              <el-button @click="openDirectoryPicker('scanRoot', scanRoot)">浏览</el-button>
              <el-button :loading="scanPreflightLoading" @click="loadScanPreflight()">预检</el-button>
            </div>
            <p v-if="scanPreflight" class="preflight-line">{{ scanPreflightLine }}</p>
          </div>
          <div class="wizard-step">
            <b>2. 检查本地推理</b>
            <p>{{ statusLine }}</p>
          </div>
          <div class="wizard-step">
            <b>3. 启动扫描</b>
            <p>扫描会在后台进行，刷新页面不会丢失进度和已整理结果。</p>
          </div>
        </div>
        <template #footer>
          <el-button @click="dismissWizard">稍后</el-button>
          <el-button type="primary" @click="startScan">开始扫描</el-button>
        </template>
      </el-dialog>

      <el-dialog v-model="libraryDialogVisible" title="媒体库管理" width="720px">
        <section class="library-panel">
          <div class="library-form">
            <el-input v-model="newLibrary.name" placeholder="名称，例如 手机照片" />
            <el-input v-model="newLibrary.path" placeholder="手动选择媒体库目录" />
            <el-checkbox v-model="newLibrary.enabled">启用</el-checkbox>
            <el-button @click="openDirectoryPicker('newLibrary', newLibrary.path)">浏览</el-button>
            <el-button type="primary" @click="addLibrary">添加</el-button>
          </div>
          <div class="library-actions">
            <el-button @click="scanAllLibraries(false)">扫描全部</el-button>
            <el-button @click="scanAllLibraries(true)">仅扫描新增</el-button>
          </div>
          <ul class="library-list">
            <li v-for="library in libraries" :key="library.id">
              <div>
                <b>{{ library.name }}</b>
                <span :title="library.path">{{ library.path }}</span>
                <small>{{ formatNumber(library.media_count) }} 媒体 · 上次扫描 {{ formatTime(library.last_scan_at) }}</small>
              </div>
              <div class="library-row-actions">
                <el-button size="small" @click="toggleLibrary(library)">{{ library.enabled ? '禁用' : '启用' }}</el-button>
                <el-button size="small" @click="scanLibrary(library, true)">扫新增</el-button>
                <el-button size="small" type="primary" @click="scanLibrary(library, false)">扫描</el-button>
              </div>
            </li>
          </ul>
        </section>
      </el-dialog>

      <el-dialog v-model="directoryDialogVisible" title="选择本地目录" width="760px">
        <section class="directory-picker">
          <div class="directory-current">
            <el-input v-model="directoryPath" placeholder="选择一个目录" @keyup.enter="browseDirectory(directoryPath)" />
            <el-button @click="browseDirectory(directoryPath)">打开</el-button>
            <el-button :disabled="!directoryPath" type="primary" @click="chooseDirectory(directoryPath)">使用此目录</el-button>
          </div>
          <div class="directory-nav">
            <el-button size="small" @click="browseDirectory('')">磁盘</el-button>
            <el-button size="small" :disabled="!directoryParent" @click="browseDirectory(directoryParent)">上一级</el-button>
            <span v-if="directoryError">{{ directoryError }}</span>
          </div>
          <ul v-loading="directoryLoading" class="directory-list">
            <li v-for="item in directoryChildren" :key="item.path">
              <button @dblclick="browseDirectory(item.path)" @click="directoryPath = item.path">
                <b>{{ item.name }}</b>
                <span>{{ item.path }}</span>
              </button>
              <el-button size="small" @click="browseDirectory(item.path)">进入</el-button>
              <el-button size="small" type="primary" @click="chooseDirectory(item.path)">选择</el-button>
            </li>
          </ul>
        </section>
      </el-dialog>

      <el-dialog v-model="operationLogVisible" title="操作日志" width="760px">
        <section class="operation-log-panel">
          <div class="log-summary">共 {{ formatNumber(operationLogTotal) }} 条，显示最近 {{ formatNumber(operationLog.length) }} 条</div>
          <ul class="operation-log-list">
            <li v-for="operation in operationLog" :key="operation.id">
              <div>
                <b>{{ operationLabel(operation) }}</b>
                <span>{{ operationDescription(operation) }}</span>
                <small>{{ formatTime(operation.time) }}</small>
              </div>
              <button
                v-if="!operation.undone_at && operation.id === latestUndoableId"
                class="inline-link"
                @click="undoOperation(operation)"
              >撤销</button>
              <b v-else class="log-state">{{ operation.undone_at ? '已撤销' : '' }}</b>
            </li>
          </ul>
        </section>
      </el-dialog>

      <el-dialog v-model="taskErrorDialogVisible" title="任务错误中心" width="820px">
        <section class="operation-log-panel">
          <div class="log-summary">共 {{ formatNumber(taskErrorTotal) }} 条错误，显示最近 {{ formatNumber(taskErrors.length) }} 条</div>
          <ul class="operation-log-list error-log-list">
            <li v-for="error in taskErrors" :key="error.id">
              <div>
                <b :title="error.path">{{ error.path || error.root || error.kind }}</b>
                <span>{{ error.message }}</span>
                <small>{{ formatTime(error.created_at) }} · {{ error.kind || '-' }}</small>
              </div>
              <b class="log-state">{{ error.task_id.slice(0, 8) }}</b>
            </li>
          </ul>
        </section>
      </el-dialog>

      <el-dialog v-model="evaluationReportDialogVisible" title="评估报告详情" width="900px">
        <section v-if="evaluationReportDetail" class="evaluation-report-panel">
          <div class="evaluation-report-head">
            <div>
              <b>{{ evaluationReportDetail.report_path || evaluationReportDetail.name || 'evaluation report' }}</b>
              <span>
                模型 {{ shortModelVersion(evaluationReportDetail.index_model_version) }}
                · {{ evaluationReportDetail.index_model_type || 'unknown' }}
                · {{ formatTime(evaluationReportDetail.created_at) }}
              </span>
            </div>
            <em :class="['model-state-badge', reportTrustClass(evaluationReportDetail)]">{{ reportTrustText(evaluationReportDetail) }}</em>
          </div>
          <div class="evaluation-metrics">
            <div v-for="metric in evaluationReportMetricRows(evaluationReportDetail)" :key="'eval-metric-' + metric.label">
              <span>{{ metric.label }}</span>
              <b>{{ metric.value }}</b>
            </div>
          </div>
          <section class="report-section">
            <h3>质量门禁</h3>
            <p>{{ evaluationReportDetail.quality_gate?.status || '-' }} · {{ evaluationReportDetail.quality_gate?.message || '-' }}</p>
          </section>
          <section v-if="evaluationReportItems(evaluationReportDetail, 'action_items', 8).length" class="report-section">
            <h3>行动建议</h3>
            <ul class="report-list">
              <li v-for="item in evaluationReportItems(evaluationReportDetail, 'action_items', 8)" :key="'eval-action-' + item.type + '-' + item.message">
                <b>{{ item.priority || '-' }}</b>
                <span>{{ item.message || item.type }}</span>
              </li>
            </ul>
          </section>
          <section v-if="evaluationReportItems(evaluationReportDetail, 'confusions', 12).length" class="report-section">
            <h3>易混淆人物</h3>
            <ul class="report-list compact">
              <li v-for="item in evaluationReportItems(evaluationReportDetail, 'confusions', 12)" :key="'eval-confusion-' + item.expected + '-' + item.predicted">
                <b>{{ item.count }}</b>
                <span>{{ item.expected }} -> {{ item.predicted }}</span>
              </li>
            </ul>
          </section>
          <section v-if="evaluationReportPeopleRows(evaluationReportDetail).length" class="report-section">
            <h3>人物表现</h3>
            <div class="report-table">
              <div class="report-table-row head">
                <span>人物</span><span>样本</span><span>准确</span><span>unknown</span><span>误识别</span>
              </div>
              <div v-for="person in evaluationReportPeopleRows(evaluationReportDetail)" :key="'eval-person-' + person.label" class="report-table-row">
                <span>{{ person.label }}</span>
                <span>{{ formatNumber(person.evaluated || 0) }} / {{ formatNumber(person.files || 0) }}</span>
                <span>{{ formatPercent(person.accuracy) }}</span>
                <span>{{ formatPercent(person.unknown_rate) }}</span>
                <span>{{ formatNumber(person.wrong || 0) }}</span>
              </div>
            </div>
          </section>
          <section v-if="evaluationReportItems(evaluationReportDetail, 'too_few_samples', 12).length" class="report-section">
            <h3>样本不足</h3>
            <ul class="report-list compact">
              <li v-for="item in evaluationReportItems(evaluationReportDetail, 'too_few_samples', 12)" :key="'eval-few-' + item.label">
                <b>{{ item.label }}</b>
                <span>{{ formatNumber(item.evaluated || 0) }} / {{ formatNumber(item.files || 0) }} 样本</span>
              </li>
            </ul>
          </section>
          <section v-if="evaluationReportItems(evaluationReportDetail, 'low_quality_samples', 10).length" class="report-section">
            <h3>低质量样本</h3>
            <ul class="report-list">
              <li v-for="item in evaluationReportItems(evaluationReportDetail, 'low_quality_samples', 10)" :key="'eval-low-' + item.path">
                <b>{{ formatPercent(item.quality_score) }}</b>
                <span :title="item.path">{{ item.label }} · {{ item.path }}</span>
              </li>
            </ul>
          </section>
        </section>
        <section v-else class="evaluation-report-panel">
          <p>{{ evaluationReportLoading ? '正在读取评估报告' : '暂无评估报告详情' }}</p>
        </section>
      </el-dialog>

      <el-dialog v-model="faceModelConfusionDialogVisible" title="易混淆人物复核" width="860px">
        <section class="confusion-panel">
          <div class="log-summary">
            共 {{ formatNumber(faceModelConfusions?.summary?.count || 0) }} 组风险。先分别打开人物核对照片，再按真实身份决定是否合并。
          </div>
          <div class="confusion-filter-row">
            <el-segmented
              v-model="faceModelConfusionFilter"
              :options="[
                { label: '未处理', value: 'unreviewed' },
                { label: '已处理', value: 'reviewed' },
                { label: '不同人', value: 'distinct' },
                { label: '同一人', value: 'same_person' },
                { label: '全部', value: 'all' },
              ]"
            />
            <el-select v-model="faceModelConfusionSuggestionFilter" class="confusion-suggestion-filter" size="small" filterable>
              <el-option
                v-for="option in faceModelConfusionSuggestionOptions"
                :key="'confusion-suggestion-filter-' + option.value"
                :label="option.label"
                :value="option.value"
              />
            </el-select>
            <el-button size="small" type="primary" plain @click="jumpToNextFaceModelConfusion">下一组</el-button>
            <el-button size="small" :loading="confusionReportBusy" @click="exportFaceModelConfusionReport(true)">导出当前复核包</el-button>
            <small>{{ faceModelConfusionReviewSummary }}</small>
          </div>
          <div v-if="faceModelConfusionAliasGroups.length" class="strict-candidate-list">
            <small class="strict-candidate-summary">{{ faceModelConfusionAliasGroupSummary }}</small>
            <div
              v-for="group in faceModelConfusionAliasGroups"
              :key="'confusion-alias-group-' + group.canonical"
              :class="['strict-candidate-row', faceModelAliasGroupStateClass(group)]"
            >
              <b>{{ group.canonical || '标签别名' }}</b>
              <em>{{ formatNumber(group.member_count || 0) }} 个标签</em>
              <span>{{ faceModelAliasGroupMembers(group) }}</span>
              <small>{{ faceModelAliasGroupEvidence(group) }}</small>
              <el-button
                size="small"
                type="warning"
                plain
                :loading="aliasGroupMergePreviewBusy"
                @click.stop="previewFaceModelAliasGroupMerge(group)"
              >预检</el-button>
              <el-button
                size="small"
                type="warning"
                plain
                :loading="aliasGroupReviewBusy"
                :disabled="faceModelAliasGroupActionDisabled(group)"
                @click.stop="reviewFaceModelAliasGroup(group)"
              >{{ faceModelAliasGroupActionLabel(group) }}</el-button>
              <el-button
                size="small"
                type="warning"
                plain
                :loading="aliasGroupMergeBusy"
                :disabled="faceModelAliasGroupMergeDisabled(group)"
                @click.stop="mergeFaceModelAliasGroup(group)"
              >{{ faceModelAliasGroupMergeLabel(group) }}</el-button>
            </div>
          </div>
          <div class="review-workflow">
            <div class="review-workflow-steps">
              <span :class="faceModelReviewStepClasses.review">复核</span>
              <span :class="faceModelReviewStepClasses.export">更新索引</span>
              <span :class="faceModelReviewStepClasses.evaluate">重新评估</span>
            </div>
            <div>
              <b>{{ faceModelReviewWorkflowText }}</b>
              <small>{{ faceModelReviewWorkflowHint }}</small>
            </div>
            <div class="review-workflow-actions">
              <el-button
                size="small"
                type="primary"
                plain
                :loading="faceModelBusy"
                :disabled="faceModelReviewWorkflowState === 'missing' || faceModelReviewWorkflowState === 'exporting'"
                @click="startFaceModelExportTask('database')"
              >更新索引</el-button>
              <el-button
                size="small"
                :loading="evaluationBusy"
                :disabled="faceModelReviewWorkflowState === 'needs_export' || faceModelReviewWorkflowState === 'exporting' || faceModelReviewWorkflowState === 'missing'"
                @click="startEvaluationReport"
              >重新评估</el-button>
            </div>
          </div>
          <ul class="confusion-list">
            <li
              v-for="item in faceModelConfusionFilteredItems"
              :key="item.left.cluster_id + '-' + item.right.cluster_id"
              :data-confusion-key="faceModelConfusionPairKey(item)"
              :class="faceModelConfusionItemClass(item)"
            >
              <header>
                <span :class="['confusion-risk', item.risk]">{{ confusionRiskLabel(item.risk) }}</span>
                <div>
                  <b>{{ item.left?.name || ('#' + item.left?.cluster_id) }} ↔ {{ item.right?.name || ('#' + item.right?.cluster_id) }}</b>
                  <small v-if="item.source === 'report'">报告风险 · {{ item.reason || item.risk }} · {{ item.report_name || '-' }}</small>
                  <small v-else>相似度 {{ formatPercent(item.similarity) }} · margin {{ formatPercent(item.expected_margin) }} · {{ item.reason || item.risk }}</small>
                  <small v-if="isFaceModelConfusionReviewed(item)" class="confusion-reviewed">已确认不同人 · {{ formatTime(item.review?.updated_at || item.review?.created_at) }}</small>
                  <small v-else-if="isFaceModelConfusionSamePerson(item)" class="confusion-reviewed">已标记同一人 · 建议合并人物 · {{ formatTime(item.review?.updated_at || item.review?.created_at) }}</small>
                </div>
              </header>
              <section v-if="item.suggestion" :class="['confusion-suggestion', confusionSuggestionClass(item)]">
                <b>{{ item.suggestion.label }}</b>
                <span v-for="line in confusionSuggestionLines(item)" :key="'confusion-suggestion-' + item.left.cluster_id + '-' + item.right.cluster_id + '-' + line">{{ line }}</span>
              </section>
              <div class="confusion-pair">
                <article>
                  <img v-if="item.left?.cover_url" :src="item.left.cover_url" alt="" loading="lazy" />
                  <span v-else class="cluster-avatar placeholder"></span>
                  <div>
                    <b>{{ item.left?.name || ('人物 ' + item.left?.cluster_id) }}</b>
                    <small>{{ confusionSideMeta(item.left) }}</small>
                    <small v-if="item.left?.prototype_id">prototype {{ item.left?.prototype_id }} · 质量 {{ formatPercent(item.left?.prototype_avg_quality) }}</small>
                    <small v-else>来源 {{ item.source === 'report' ? '评估/校准报告' : '人物索引' }}</small>
                  </div>
                  <div v-if="item.left?.samples?.length" class="confusion-samples">
                    <button
                      v-for="sample in item.left.samples"
                      :key="'left-sample-' + item.left.cluster_id + '-' + sample.id"
                      type="button"
                      :title="sample.filename + ' · 质量 ' + formatPercent(sample.quality_score)"
                      @click="selectFaceModelConfusionSide(item.left)"
                    >
                      <img :src="sample.face_url" alt="" loading="lazy" />
                    </button>
                  </div>
                  <div class="confusion-actions">
                    <el-button size="small" @click="selectFaceModelConfusionSide(item.left)">打开</el-button>
                    <el-button size="small" type="warning" plain @click="mergeFaceModelConfusion(item, 'left')">合并到此</el-button>
                  </div>
                </article>
                <article>
                  <img v-if="item.right?.cover_url" :src="item.right.cover_url" alt="" loading="lazy" />
                  <span v-else class="cluster-avatar placeholder"></span>
                  <div>
                    <b>{{ item.right?.name || ('人物 ' + item.right?.cluster_id) }}</b>
                    <small>{{ confusionSideMeta(item.right) }}</small>
                    <small v-if="item.right?.prototype_id">prototype {{ item.right?.prototype_id }} · 质量 {{ formatPercent(item.right?.prototype_avg_quality) }}</small>
                    <small v-else>来源 {{ item.source === 'report' ? '评估/校准报告' : '人物索引' }}</small>
                  </div>
                  <div v-if="item.right?.samples?.length" class="confusion-samples">
                    <button
                      v-for="sample in item.right.samples"
                      :key="'right-sample-' + item.right.cluster_id + '-' + sample.id"
                      type="button"
                      :title="sample.filename + ' · 质量 ' + formatPercent(sample.quality_score)"
                      @click="selectFaceModelConfusionSide(item.right)"
                    >
                      <img :src="sample.face_url" alt="" loading="lazy" />
                    </button>
                  </div>
                  <div class="confusion-actions">
                    <el-button size="small" @click="selectFaceModelConfusionSide(item.right)">打开</el-button>
                    <el-button size="small" type="warning" plain @click="mergeFaceModelConfusion(item, 'right')">合并到此</el-button>
                  </div>
                </article>
              </div>
              <footer class="confusion-decision">
                <el-button
                  size="small"
                  type="success"
                  plain
                  :disabled="hasFaceModelConfusionReview(item)"
                  @click="markFaceModelConfusionDistinct(item)"
                >
                  {{ isFaceModelConfusionReviewed(item) ? '已确认不同人' : '确认不同人' }}
                </el-button>
                <el-button
                  size="small"
                  type="warning"
                  plain
                  :disabled="hasFaceModelConfusionReview(item)"
                  @click="markFaceModelConfusionSamePerson(item)"
                >
                  {{ isFaceModelConfusionSamePerson(item) ? '已标记同一人' : '标记同一人' }}
                </el-button>
                <el-button
                  v-if="hasFaceModelConfusionReview(item)"
                  size="small"
                  plain
                  @click="clearFaceModelConfusionReview(item)"
                >
                  撤销判断
                </el-button>
              </footer>
            </li>
          </ul>
          <div v-if="!faceModelConfusionFilteredItems.length" class="empty-hint">
            当前筛选下没有需要显示的混淆项。
          </div>
        </section>
      </el-dialog>

      <el-dialog v-model="mixedDialogVisible" title="疑似混入解释" width="760px">
        <section class="mixed-panel">
          <div class="log-summary">按置信度和同簇相似度排序，优先检查最可疑的人物。</div>
          <ul class="mixed-list">
            <li v-for="cluster in mixedClusters" :key="cluster.id" @click="selectMixedCluster(cluster)">
              <img v-if="cluster.cover_url" :src="cluster.cover_url" alt="" loading="lazy" />
              <span v-else class="cluster-avatar placeholder"></span>
              <div>
                <b>{{ cluster.name }}</b>
                <span>{{ cluster.reason }}</span>
                <small>
                  {{ formatNumber(cluster.face_count) }} 人脸 · 质量 {{ formatPercent(cluster.avg_quality) }} · 相似度 {{ formatPercent(cluster.mean_similarity) }}
                </small>
              </div>
              <b class="risk-score">{{ cluster.score }}</b>
            </li>
          </ul>
        </section>
      </el-dialog>

      <el-dialog v-model="pendingFaceQueueDialogVisible" :title="pendingFaceQueueTitle" width="860px">
        <section class="pending-face-panel">
          <div class="queue-filter-row">
            <el-segmented
              v-model="pendingFaceQueueKind"
              :options="[
                { label: '全部', value: 'all' },
                { label: '未分类', value: 'unclassified' },
                { label: '高质量', value: 'high' },
                { label: '低质量', value: 'low' },
              ]"
              @change="loadPendingFaceQueue"
            />
            <el-select
              v-model="pendingFaceModelFilter"
              class="queue-model-filter"
              size="small"
              filterable
              @change="loadPendingFaceQueue(pendingFaceQueueKind)"
            >
              <el-option label="全部模型" value="all" />
              <el-option label="有建议" value="suggested" />
              <el-option label="高置信" value="confident" />
              <el-option label="有分歧" value="conflict" />
              <el-option label="待判断" value="pending" />
              <el-option label="模型不可用" value="unavailable" />
            </el-select>
            <small>共 {{ formatNumber(pendingFaceQueue.length) }} 张，点击人脸即可确认归属</small>
          </div>
          <div class="pending-face-grid">
            <button
              v-for="face in pendingFaceQueue"
              :key="'pending-face-' + face.id"
              type="button"
              @click="selectPendingFace(face)"
            >
              <img :src="face.face_url" :alt="face.filename" loading="lazy" />
              <b>{{ face.cluster_name || '未分类' }}</b>
              <span>{{ face.reason }}</span>
              <small
                v-if="face.model_match"
                :class="['model-suggestion', modelMatchClass(face.model_match)]"
              >
                {{ modelMatchLabel(face.model_match) }}
              </small>
              <small>{{ face.filename }}</small>
              <small>质量 {{ formatPercent(face.quality_score) }} · {{ face.media_type === 'video' ? '视频' : '照片' }}</small>
            </button>
          </div>
        </section>
      </el-dialog>

      <el-dialog v-model="reviewQueueDialogVisible" :title="reviewQueueTitle" width="760px">
        <section class="review-queue-panel">
          <div class="log-summary">共 {{ formatNumber(reviewQueue.length) }} 个人物</div>
          <ul class="review-queue-list">
            <li
              v-for="cluster in reviewQueue"
              :key="cluster.id"
              :class="{ current: String(cluster.id) === String(currentClusterId) }"
              @click="selectReviewCluster(cluster)"
            >
              <img v-if="cluster.cover_url" :src="cluster.cover_url" alt="" loading="lazy" />
              <span v-else class="cluster-avatar placeholder"></span>
              <div>
                <b>{{ cluster.name }}</b>
                <span>{{ cluster.reason }}</span>
                <small>
                  {{ formatNumber(cluster.face_count) }} 人脸 · {{ formatNumber(cluster.image_count) }} 照片 · {{ formatNumber(cluster.video_count) }} 视频 · 质量 {{ formatPercent(cluster.avg_quality) }}
                </small>
              </div>
              <span :class="['queue-kind', cluster.kind]">{{ cluster.kind === 'high' ? '高' : '低' }}</span>
            </li>
          </ul>
        </section>
      </el-dialog>
    </div>
  `,
});

faceAlbumApp.config.errorHandler = (error, instance, info) => {
  const message = error?.stack || error?.message || String(error);
  window.__faceAlbumLastError = { message, info, time: new Date().toISOString() };
  console.error("FaceAlbumManager UI error", info, error);
  const mount = document.querySelector("#app");
  if (mount) {
    mount.dataset.lastError = `${info || "render"}: ${message}`;
  }
};

faceAlbumApp.config.warnHandler = (message, instance, trace) => {
  window.__faceAlbumLastWarning = { message, trace, time: new Date().toISOString() };
  console.warn("FaceAlbumManager UI warning", message, trace);
};

faceAlbumApp.use(ElementPlus).mount("#app");
