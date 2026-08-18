import React, { useEffect, useRef, useState } from 'react';
import axios from 'axios';
import {
  Activity,
  Bot,
  Copy,
  Expand,
  Send,
  Terminal,
  User,
  X,
} from 'lucide-react';

const API_BASE_URL = 'http://127.0.0.1:8000';

const STCHATGPT_DEFAULT_BASE_URL = 'https://api-ai-bridge.st.com/chatgpt/api/client-apps';
const STCHATGPT_DEFAULT_CLIENT_APP_NAME = 'stm32-cube-client-app';
const STCHATGPT_DEFAULT_PERSONA = 'st_copilot';
const STCHATGPT_DEFAULT_REASONING_EFFORT = 'none';

const ALLOWED_PROVIDER_VALUES = new Set(['auto', 'ollama', 'openai', 'stchatgpt']);

const normalizeProviderValue = (value) =>
  ALLOWED_PROVIDER_VALUES.has(String(value || '').trim().toLowerCase())
    ? String(value).trim().toLowerCase()
    : 'auto';

const App = () => {
  const [input, setInput] = useState('');
  const [messages, setMessages] = useState([]);
  const [loading, setLoading] = useState(false);
  const [viewer, setViewer] = useState({
    open: false,
    title: '',
    content: '',
  });
  const [confirmationModal, setConfirmationModal] = useState({
    open: false,
    action: null,
    sourceMessage: '',
  });

  const [stChatGPTConfig, setStChatGPTConfig] = useState({
    open: false,
    loading: false,
    saving: false,
    loaded: false,
    configured: false,
    error: '',
    apiKeyMasked: '',
    data: {
      api_key: '',
      base_url: STCHATGPT_DEFAULT_BASE_URL,
      client_app_name: STCHATGPT_DEFAULT_CLIENT_APP_NAME,
      persona: STCHATGPT_DEFAULT_PERSONA,
      remote_user: '',
      reasoning_effort: STCHATGPT_DEFAULT_REASONING_EFFORT,
    },
  });

  const previousProviderRef = useRef('auto');

  const [llmProvider, setLlmProvider] = useState(() => {
    if (typeof window === 'undefined') return 'auto';
    try {
      return normalizeProviderValue(window.localStorage.getItem('llmProvider') || 'auto');
    } catch (err) {
      console.warn('Could not read the stored LLM provider, defaulting to auto:', err);
      return 'auto';
    }
  });

  // NEW: MCP tools catalog modal
  const [toolsCatalog, setToolsCatalog] = useState({
    open: false,
    loading: false,
    error: '',
    data: null,
  });

  const scrollRef = useRef(null);
  const inputRef = useRef(null);
  const lastAutoOpenedActionKeyRef = useRef('');
  const lastToolsCatalogRequestRef = useRef('');

  const formatTime = () =>
    new Date().toLocaleTimeString([], { hour: '2-digit', minute: '2-digit' });

  const scrollToBottom = () => {
    if (scrollRef.current) {
      scrollRef.current.scrollTop = scrollRef.current.scrollHeight;
    }
  };

  const autoResizeInput = () => {
    if (!inputRef.current) return;
    inputRef.current.style.height = 'auto';
    inputRef.current.style.height = `${Math.min(inputRef.current.scrollHeight, 180)}px`;
  };

  const getProviderLabel = () => {
    if (llmProvider === 'ollama') return 'Local LLM Mode';
    if (llmProvider === 'openai' || llmProvider === 'stchatgpt') return 'Cloud ST ChatGPT Mode';
    return 'Auto Mode';
  };

  const getLoadingLabel = () => {
    if (llmProvider === 'ollama') return 'Analyzing via local LLM...';
    if (llmProvider === 'openai' || llmProvider === 'stchatgpt') return 'Analyzing via ST ChatGPT...';
    return 'Analyzing Jenkins data...';
  };

  useEffect(() => {
    try {
      window.localStorage.setItem('llmProvider', llmProvider);
    } catch (err) {
      console.warn('Could not persist the LLM provider selection:', err);
    }
  }, [llmProvider]);

  useEffect(() => {
    scrollToBottom();
  }, [messages, loading, viewer.open, confirmationModal.open, toolsCatalog.open]);

  useEffect(() => {
    autoResizeInput();
  }, [input]);

  useEffect(() => {
    const onKeyDown = (e) => {
      if (e.key === 'Escape') {
        if (confirmationModal.open) {
          closeConfirmationModal();
          return;
        }
        if (viewer.open) {
          setViewer({ open: false, title: '', content: '' });
          return;
        }
        if (toolsCatalog.open) {
          setToolsCatalog((prev) => ({ ...prev, open: false }));
        }
        if (stChatGPTConfig.open) {
          closeStChatGPTConfigModal(true);
        }
      }
    };

    window.addEventListener('keydown', onKeyDown);
    return () => window.removeEventListener('keydown', onKeyDown);
  }, [viewer.open, confirmationModal.open, toolsCatalog.open, stChatGPTConfig.open]);

  useEffect(() => {
    // Auto-open confirmation modal for newly received confirmation-required actions
    for (let idx = messages.length - 1; idx >= 0; idx -= 1) {
      const m = messages[idx];
      if (
        m?.role === 'ai' &&
        m?.action &&
        m.action.requires_confirmation &&
        m.action.status === 'confirmation_required'
      ) {
        const key = `${idx}:${m.action.type}:${m.action.confirmation_text || m.action.target || ''}`;
        if (lastAutoOpenedActionKeyRef.current !== key) {
          lastAutoOpenedActionKeyRef.current = key;
          setConfirmationModal({
            open: true,
            action: m.action,
            sourceMessage: m.content || '',
          });
        }
        return;
      }
    }
  }, [messages]);

  const normalizeCode = (text = '') =>
    String(text)
      .replace(/^```(?:[a-zA-Z0-9_-]+)?\s*/g, '')
      .replace(/\s*```$/g, '')
      .trim();

  const stripMarkdownFences = (text = '') =>
    String(text)
      .replace(/^```(?:[a-zA-Z0-9_-]+)?\s*/g, '')
      .replace(/\s*```$/g, '')
      .trim();

  const normalizeForCompare = (text = '') =>
    stripMarkdownFences(String(text))
      .replace(/\r\n/g, '\n')
      .replace(/\r/g, '\n')
      .trim();

  const scriptsAreEffectivelyEqual = (a = '', b = '') =>
    normalizeForCompare(a) === normalizeForCompare(b);

  const safeJsonParse = (text) => {
    try {
      return JSON.parse(text);
    } catch {
      return null;
    }
  };

  const looksLikeJson = (text) => {
    if (typeof text !== 'string') return false;
    const t = text.trim();
    return (
      (t.startsWith('{') && t.endsWith('}')) ||
      (t.startsWith('[') && t.endsWith(']'))
    );
  };

  const formatPlainReply = (text = '') => {
    const s = String(text || '').trim();
    if (!s) return '';

    return s
      .replace(/\r\n/g, '\n')
      .replace(/\r/g, '\n')
      .replace(/\t/g, '  ')
      .trim();
  };

  const normalizeStringArray = (value) => {
    if (Array.isArray(value)) {
      return value.map((item) => String(item).trim()).filter(Boolean);
    }
    if (typeof value === 'string' && value.trim()) {
      return [value.trim()];
    }
    return [];
  };

  const normalizeBuildNumberArray = (value) => {
    const expandRange = (s) => {
      const m = String(s).trim().match(/^(\d+)\s*-\s*(\d+)$/);
      if (!m) return null;
      const start = Number(m[1]);
      const end = Number(m[2]);
      if (Number.isNaN(start) || Number.isNaN(end)) return null;
      const out = [];
      const step = end >= start ? 1 : -1;
      for (let i = start; step > 0 ? i <= end : i >= end; i += step) {
        out.push(String(i));
      }
      return out;
    };

    if (Array.isArray(value)) {
      const out = [];
      value.forEach((item) => {
        if (typeof item === 'string') {
          const range = expandRange(item);
          if (range) {
            out.push(...range);
            return;
          }
        }
        const s = String(item).trim();
        if (s) out.push(s);
      });
      return [...new Set(out)];
    }

    if (typeof value === 'string' && value.trim()) {
      if (value.includes(',')) {
        return [...new Set(value.split(',').map((item) => String(item).trim()).filter(Boolean))];
      }
      const range = expandRange(value);
      if (range) return range;
      return [value.trim()];
    }

    if (value !== null && value !== undefined && String(value).trim()) {
      return [String(value).trim()];
    }

    return [];
  };

  const normalizeProposedFix = (fix) => {
    if (!fix || typeof fix !== 'object' || Array.isArray(fix)) return null;

    const rootCauseRaw = fix.root_cause ?? fix.rootCause ?? '';
    const analysisRaw = fix.analysis ?? fix.summary ?? '';

    const normalized = {
      ...fix,
      job_name: typeof fix.job_name === 'string' ? fix.job_name : '',
      script_type: fix.script_type === 'bash' ? 'bash' : 'groovy',
      old_script: typeof fix.old_script === 'string' ? fix.old_script : '',
      new_script: typeof fix.new_script === 'string' ? fix.new_script : '',
      explanation: typeof fix.explanation === 'string' ? fix.explanation : '',
      detected_issues: normalizeStringArray(
        fix.detected_issues ?? fix.detectedIssues ?? []
      ),
      root_cause: typeof rootCauseRaw === 'string' ? rootCauseRaw.trim() : '',
      analysis: typeof analysisRaw === 'string' ? analysisRaw.trim() : '',
    };

    normalized.has_real_diff = !scriptsAreEffectivelyEqual(
      normalized.old_script,
      normalized.new_script
    );

    if (
      !normalized.job_name ||
      !normalized.old_script ||
      !normalized.new_script ||
      !normalized.explanation
    ) {
      return null;
    }

    return normalized;
  };

  const normalizeActionMeta = (action) => {
    if (!action || typeof action !== 'object' || Array.isArray(action)) return null;

    const rawTargets = action.targets ?? [];
    const rawBuildNumbers = action.build_numbers ?? [];
    const rawConfirmationText = action.confirmation_text ?? action.confirmationText ?? '';
    const rawTarget = action.target ?? '';

    return {
      ...action,
      type: typeof action.type === 'string' ? action.type : '',
      label: typeof action.label === 'string' ? action.label : '',
      severity:
        action.severity === 'danger' ||
        action.severity === 'warning' ||
        action.severity === 'success' ||
        action.severity === 'info'
          ? action.severity
          : 'info',
      target: typeof rawTarget === 'string' ? rawTarget.trim() : '',
      targets: normalizeStringArray(rawTargets),
      build_numbers: normalizeBuildNumberArray(rawBuildNumbers),
      requires_confirmation: Boolean(
        action.requires_confirmation ?? action.confirmation_required ?? false
      ),
      confirmation_text:
        typeof rawConfirmationText === 'string' ? rawConfirmationText.trim() : '',
      status: typeof action.status === 'string' ? action.status : '',
      job_name: typeof action.job_name === 'string' ? action.job_name : '',
    };
  };

  const inferActionMetaFromReply = (replyText = '') => {
    const text = String(replyText || '').trim();
    if (!text) return null;

    const mk = (base) => ({
      ...base,
      requires_confirmation: Boolean(base.requires_confirmation),
    });

    let match = text.match(
      /I can delete Jenkins job '([^']+)', but this is a destructive action\. Please confirm by replying:\s*`confirm delete ([^`]+)`\./i
    );
    if (match) {
      return mk({
        type: 'delete_job',
        label: 'Delete job',
        severity: 'danger',
        status: 'confirmation_required',
        target: `Job: ${match[1]}`,
        job_name: match[1],
        confirmation_text: `confirm delete ${match[2]}`,
        requires_confirmation: true,
      });
    }

    match = text.match(
      /I can delete build '([^']+)' of job '([^']+)', but this is destructive\. Please confirm by replying:\s*`confirm delete build ([^`]+)`\./i
    );
    if (match) {
      return mk({
        type: 'delete_build',
        label: 'Delete build',
        severity: 'danger',
        status: 'confirmation_required',
        target: `Build ${match[1]} of job ${match[2]}`,
        job_name: match[2],
        build_number: match[1],
        confirmation_text: `confirm delete build ${match[1]} of ${match[2]}`,
        requires_confirmation: true,
      });
    }

    match = text.match(
      /I can abort build '([^']+)' of job '([^']+)', but I need explicit confirmation\. Please confirm with:?\s*`confirm abort build ([^`]+)`\./i
    );
    if (match) {
      return mk({
        type: 'abort_build',
        label: 'Abort build',
        severity: 'warning',
        status: 'confirmation_required',
        target: `Build ${match[1]} of job ${match[2]}`,
        job_name: match[2],
        build_number: match[1],
        confirmation_text: `confirm abort build ${match[1]} of ${match[2]}`,
        requires_confirmation: true,
      });
    }

    match = text.match(
      /I can wipe the workspace for job '([^']+)', but this is destructive\. Please confirm by replying:\s*`confirm wipe workspace of ([^`]+)`\./i
    );
    if (match) {
      return mk({
        type: 'wipe_workspace',
        label: 'Wipe workspace',
        severity: 'danger',
        status: 'confirmation_required',
        target: `Job: ${match[1]}`,
        job_name: match[1],
        confirmation_text: `confirm wipe workspace of ${match[2]}`,
        requires_confirmation: true,
      });
    }

    match = text.match(
      /I can delete these Jenkins jobs:\s*(.*?)\.\s*This is a destructive action\. Please confirm by replying:\s*`([^`]+)`\./i
    );
    if (match) {
      const jobs = match[1].split(',').map((s) => s.trim()).filter(Boolean);
      return mk({
        type: 'delete_jobs',
        label: 'Delete jobs',
        severity: 'danger',
        status: 'confirmation_required',
        target: `Jobs: ${jobs.join(', ')}`,
        targets: jobs,
        confirmation_text: match[2],
        requires_confirmation: true,
      });
    }

    match = text.match(
      /I can delete builds '([^']+)' of job '([^']+)', but this is destructive\. Please confirm by replying:\s*`([^`]+)`\./i
    );
    if (match) {
      const builds = match[1].split(',').map((s) => s.trim()).filter(Boolean);
      return mk({
        type: 'delete_builds',
        label: 'Delete builds',
        severity: 'danger',
        status: 'confirmation_required',
        target: `Builds ${builds.join(', ')} of job ${match[2]}`,
        build_numbers: builds,
        job_name: match[2],
        confirmation_text: match[3],
        requires_confirmation: true,
      });
    }

    match = text.match(
      /I can abort builds '([^']+)' of job '([^']+)', but I need explicit confirmation\. Please confirm with:?\s*`([^`]+)`\./i
    );
    if (match) {
      const builds = match[1].split(',').map((s) => s.trim()).filter(Boolean);
      return mk({
        type: 'abort_builds',
        label: 'Abort builds',
        severity: 'warning',
        status: 'confirmation_required',
        target: `Builds ${builds.join(', ')} of job ${match[2]}`,
        build_numbers: builds,
        job_name: match[2],
        confirmation_text: match[3],
        requires_confirmation: true,
      });
    }

    match = text.match(
      /I can wipe the workspaces of these Jenkins jobs:\s*(.*?)\.\s*This is destructive\. Please confirm by replying:\s*`([^`]+)`\./i
    );
    if (match) {
      const jobs = match[1].split(',').map((s) => s.trim()).filter(Boolean);
      return mk({
        type: 'wipe_workspaces',
        label: 'Wipe workspaces',
        severity: 'danger',
        status: 'confirmation_required',
        target: `Jobs: ${jobs.join(', ')}`,
        targets: jobs,
        confirmation_text: match[2],
        requires_confirmation: true,
      });
    }

    match = text.match(/^Jenkins job '([^']+)' has been deleted successfully\.$/i);
    if (match) {
      return mk({
        type: 'delete_job',
        label: 'Delete job',
        severity: 'danger',
        status: 'success',
        target: `Job: ${match[1]}`,
        job_name: match[1],
        requires_confirmation: false,
      });
    }

    match = text.match(/^Build triggered for job '([^']+)'\.$/i);
    if (match) {
      return mk({
        type: 'trigger_build',
        label: 'Trigger build',
        severity: 'success',
        status: 'success',
        target: `Job: ${match[1]}`,
        job_name: match[1],
        requires_confirmation: false,
      });
    }

    match = text.match(/^Jenkins build '([^']+)' of job '([^']+)' has been deleted successfully\.$/i);
    if (match) {
      return mk({
        type: 'delete_build',
        label: 'Delete build',
        severity: 'danger',
        status: 'success',
        target: `Build ${match[1]} of job ${match[2]}`,
        job_name: match[2],
        build_number: match[1],
        requires_confirmation: false,
      });
    }

    match = text.match(/^Abort requested for build '([^']+)' of job '([^']+)'\.$/i);
    if (match) {
      return mk({
        type: 'abort_build',
        label: 'Abort build',
        severity: 'warning',
        status: 'success',
        target: `Build ${match[1]} of job ${match[2]}`,
        job_name: match[2],
        build_number: match[1],
        requires_confirmation: false,
      });
    }

    match = text.match(/^Jenkins job '([^']+)' has been disabled\.$/i);
    if (match) {
      return mk({
        type: 'disable_job',
        label: 'Disable job',
        severity: 'warning',
        status: 'success',
        target: `Job: ${match[1]}`,
        job_name: match[1],
        requires_confirmation: false,
      });
    }

    match = text.match(/^Jenkins job '([^']+)' has been re-enabled\.$/i);
    if (match) {
      return mk({
        type: 'enable_job',
        label: 'Enable job',
        severity: 'success',
        status: 'success',
        target: `Job: ${match[1]}`,
        job_name: match[1],
        requires_confirmation: false,
      });
    }

    match = text.match(/^Workspace for Jenkins job '([^']+)' has been wiped\.$/i);
    if (match) {
      return mk({
        type: 'wipe_workspace',
        label: 'Wipe workspace',
        severity: 'danger',
        status: 'success',
        target: `Job: ${match[1]}`,
        job_name: match[1],
        requires_confirmation: false,
      });
    }

    match = text.match(/^Deleted (\d+)\/(\d+) jobs?\./i);
    if (match) {
      return mk({
        type: 'delete_jobs',
        label: 'Delete jobs',
        severity: 'danger',
        status: 'success',
        target: `Deleted ${match[1]} of ${match[2]} jobs`,
        requires_confirmation: false,
      });
    }

    match = text.match(/^Deleted (\d+)\/(\d+) builds? for job '([^']+)'\./i);
    if (match) {
      return mk({
        type: 'delete_builds',
        label: 'Delete builds',
        severity: 'danger',
        status: 'success',
        target: `Deleted ${match[1]} of ${match[2]} builds for job ${match[3]}`,
        job_name: match[3],
        requires_confirmation: false,
      });
    }

    match = text.match(/^Abort requested for (\d+)\/(\d+) builds? of job '([^']+)'\./i);
    if (match) {
      return mk({
        type: 'abort_builds',
        label: 'Abort builds',
        severity: 'warning',
        status: 'success',
        target: `Abort requested for ${match[1]} of ${match[2]} builds of job ${match[3]}`,
        job_name: match[3],
        requires_confirmation: false,
      });
    }

    match = text.match(/^Disabled (\d+)\/(\d+) jobs?\./i);
    if (match) {
      return mk({
        type: 'disable_jobs',
        label: 'Disable jobs',
        severity: 'warning',
        status: 'success',
        target: `Disabled ${match[1]} of ${match[2]} jobs`,
        requires_confirmation: false,
      });
    }

    match = text.match(/^Enabled (\d+)\/(\d+) jobs?\./i);
    if (match) {
      return mk({
        type: 'enable_jobs',
        label: 'Enable jobs',
        severity: 'success',
        status: 'success',
        target: `Enabled ${match[1]} of ${match[2]} jobs`,
        requires_confirmation: false,
      });
    }

    match = text.match(/^Wiped workspace for (\d+)\/(\d+) jobs?\./i);
    if (match) {
      return mk({
        type: 'wipe_workspaces',
        label: 'Wipe workspaces',
        severity: 'danger',
        status: 'success',
        target: `Wiped workspaces for ${match[1]} of ${match[2]} jobs`,
        requires_confirmation: false,
      });
    }

    match = text.match(/^Triggered (\d+)\/(\d+) build(?:s|$s$)\./i);
    if (match) {
      return mk({
        type: 'trigger_builds',
        label: 'Trigger builds',
        severity: 'success',
        status: 'success',
        target: `Triggered ${match[1]} of ${match[2]} builds`,
        requires_confirmation: false,
      });
    }

    match = text.match(/^Current Jenkins user:\s*(.+)$/i);
    if (match) {
      return mk({
        type: 'whoami',
        label: 'Current user',
        severity: 'info',
        status: 'success',
        target: match[1].trim(),
        requires_confirmation: false,
      });
    }

    match = text.match(/^Jenkins status:\s*(.+)$/i);
    if (match) {
      return mk({
        type: 'status_check',
        label: 'Jenkins status',
        severity: 'info',
        status: 'success',
        target: match[1].trim(),
        requires_confirmation: false,
      });
    }

    return null;
  };

  const extractStructuredPayload = (data) => {
    let payload = data;

    if (typeof payload === 'string' && looksLikeJson(payload)) {
      const parsed = safeJsonParse(payload);
      if (parsed && typeof parsed === 'object') {
        payload = parsed;
      }
    }

    if (!payload || typeof payload !== 'object') {
      return {
        reply: typeof payload === 'string' ? payload : 'No valid response received.',
        proposed_fix: null,
        action: null,
      };
    }

    let reply = '';
    if (typeof payload.reply === 'string') {
      reply = payload.reply;
    } else if (payload.reply && typeof payload.reply === 'object') {
      reply = JSON.stringify(payload.reply, null, 2);
    } else if (typeof payload.message === 'string') {
      reply = payload.message;
    } else if (payload.message && typeof payload.message === 'object') {
      reply = JSON.stringify(payload.message, null, 2);
    } else if (typeof payload.response === 'string') {
      reply = payload.response;
    } else if (payload.response && typeof payload.response === 'object') {
      reply = JSON.stringify(payload.response, null, 2);
    }

    let proposed_fix = payload.proposed_fix ? normalizeProposedFix(payload.proposed_fix) : null;
    let action = normalizeActionMeta(
      payload.action ?? payload.action_meta ?? payload.admin_action ?? payload.destructive_action ?? null
    );

    if (typeof reply === 'string') {
      const cleanedReply = stripMarkdownFences(reply).trim();

      if (looksLikeJson(cleanedReply)) {
        const nested = safeJsonParse(cleanedReply);
        if (nested && typeof nested === 'object') {
          if (typeof nested.reply === 'string' && nested.reply.trim()) {
            reply = nested.reply;
          } else if (nested.reply && typeof nested.reply === 'object') {
            reply = JSON.stringify(nested.reply, null, 2);
          }

          if (!proposed_fix && nested.proposed_fix) {
            proposed_fix = normalizeProposedFix(nested.proposed_fix);
          }

          if (
            !action &&
            (nested.action || nested.action_meta || nested.admin_action || nested.destructive_action)
          ) {
            action = normalizeActionMeta(
              nested.action ?? nested.action_meta ?? nested.admin_action ?? nested.destructive_action
            );
          }
        }
      }
    }

    if (!action) {
      action = inferActionMetaFromReply(reply);
    }

    if (typeof reply !== 'string') reply = String(reply ?? '');
    reply = reply.trim();

    return {
      reply: reply || 'No reply received from the server.',
      proposed_fix: proposed_fix || null,
      action: action || null,
    };
  };

  const copyToClipboard = async (text) => {
    try {
      await navigator.clipboard.writeText(text || '');
    } catch (err) {
      console.error('Copy failed:', err);
      alert('Copy failed.');
    }
  };

  const openViewer = (title, content) => {
    setViewer({
      open: true,
      title,
      content: content || '',
    });
  };

  const closeViewer = () => {
    setViewer({
      open: false,
      title: '',
      content: '',
    });
  };

  const openConfirmationModal = (action, sourceMessage = '') => {
    if (!action) return;
    setConfirmationModal({
      open: true,
      action,
      sourceMessage,
    });
  };

  const closeConfirmationModal = () => {
    setConfirmationModal({
      open: false,
      action: null,
      sourceMessage: '',
    });
  };

  const loadStChatGPTConfig = async () => {
    setStChatGPTConfig((prev) => ({
      ...prev,
      loading: true,
      error: '',
    }));

    try {
      const res = await axios.get(`${API_BASE_URL}/stchatgpt-config`);
      const payload = res.data || {};

      setStChatGPTConfig((prev) => ({
        ...prev,
        loading: false,
        loaded: true,
        configured: Boolean(payload.configured),
        apiKeyMasked: payload.api_key_masked || '',
        data: {
          api_key: '',
          base_url: payload.base_url || STCHATGPT_DEFAULT_BASE_URL,
          client_app_name: payload.client_app_name || STCHATGPT_DEFAULT_CLIENT_APP_NAME,
          persona: payload.persona || STCHATGPT_DEFAULT_PERSONA,
          remote_user: payload.remote_user || '',
          reasoning_effort: payload.reasoning_effort || STCHATGPT_DEFAULT_REASONING_EFFORT,
        },
      }));
    } catch (err) {
      setStChatGPTConfig((prev) => ({
        ...prev,
        loading: false,
        loaded: true,
        configured: false,
        error:
          err?.response?.data?.detail ||
          err?.message ||
          'Impossible de charger la configuration ST ChatGPT.',
      }));
    }
  };

  const openStChatGPTConfigModal = async () => {
    setStChatGPTConfig((prev) => ({
      ...prev,
      open: true,
      error: '',
    }));

    if (!stChatGPTConfig.loaded && !stChatGPTConfig.loading) {
      await loadStChatGPTConfig();
    }
  };

  const closeStChatGPTConfigModal = (revertProvider = false) => {
    setStChatGPTConfig((prev) => ({
      ...prev,
      open: false,
      error: '',
    }));

    if (revertProvider) {
      setLlmProvider(previousProviderRef.current || 'auto');
    }
  };

  const updateStChatGPTConfigField = (field, value) => {
    setStChatGPTConfig((prev) => ({
      ...prev,
      error: '',
      data: {
        ...prev.data,
        [field]: value,
      },
    }));
  };

  const handleProviderChange = async (nextValueRaw) => {
    const nextValue = normalizeProviderValue(nextValueRaw);

    if (nextValue === 'openai' || nextValue === 'stchatgpt') {
      previousProviderRef.current = llmProvider;
      setLlmProvider(nextValue);
      await openStChatGPTConfigModal();
      return;
    }

    setLlmProvider(nextValue);
  };

  const saveStChatGPTConfig = async () => {
    const payload = {
      api_key: stChatGPTConfig.data.api_key || '',
      base_url: stChatGPTConfig.data.base_url || '',
      client_app_name: stChatGPTConfig.data.client_app_name || '',
      persona: stChatGPTConfig.data.persona || '',
      remote_user: stChatGPTConfig.data.remote_user || '',
      reasoning_effort: stChatGPTConfig.data.reasoning_effort || 'none',
    };

    if (!payload.api_key.trim() && !stChatGPTConfig.configured) {
      setStChatGPTConfig((prev) => ({
        ...prev,
        error: 'La clé API est obligatoire lors de la première sauvegarde.',
      }));
      return;
    }

    setStChatGPTConfig((prev) => ({
      ...prev,
      saving: true,
      error: '',
    }));

    try {
      const res = await axios.post(`${API_BASE_URL}/stchatgpt-config`, payload);
      const returned = res.data || {};

      setStChatGPTConfig((prev) => ({
        ...prev,
        open: false,
        saving: false,
        loaded: true,
        configured: true,
        apiKeyMasked: returned.api_key_masked || prev.apiKeyMasked,
        error: '',
        data: {
          api_key: '',
          base_url: returned.base_url || payload.base_url || STCHATGPT_DEFAULT_BASE_URL,
          client_app_name: returned.client_app_name || payload.client_app_name || STCHATGPT_DEFAULT_CLIENT_APP_NAME,
          persona: returned.persona || payload.persona || STCHATGPT_DEFAULT_PERSONA,
          remote_user: returned.remote_user || payload.remote_user || '',
          reasoning_effort: returned.reasoning_effort || payload.reasoning_effort || STCHATGPT_DEFAULT_REASONING_EFFORT,
        },
      }));
    } catch (err) {
      setStChatGPTConfig((prev) => ({
        ...prev,
        saving: false,
        error: err?.response?.data?.detail || err?.message || 'Impossible de sauvegarder la configuration ST ChatGPT.',
      }));
    }
  };

  const insertTextIntoInput = (text) => {
    setInput(text || '');
    setTimeout(() => {
      autoResizeInput();
      if (inputRef.current) {
        inputRef.current.focus();
      }
    }, 0);
  };

  const buildUnifiedDiff = (oldText = '', newText = '') => {
    const oldLines = String(oldText || '')
      .replace(/\r\n/g, '\n')
      .replace(/\r/g, '\n')
      .split('\n');

    const newLines = String(newText || '')
      .replace(/\r\n/g, '\n')
      .replace(/\r/g, '\n')
      .split('\n');

    const m = oldLines.length;
    const n = newLines.length;

    const dp = Array.from({ length: m + 1 }, () => Array(n + 1).fill(0));

    for (let i = m - 1; i >= 0; i -= 1) {
      for (let j = n - 1; j >= 0; j -= 1) {
        if (oldLines[i] === newLines[j]) {
          dp[i][j] = dp[i + 1][j + 1] + 1;
        } else {
          dp[i][j] = Math.max(dp[i + 1][j], dp[i][j + 1]);
        }
      }
    }

    const rows = [];
    let i = 0;
    let j = 0;
    let oldNo = 1;
    let newNo = 1;

    while (i < m && j < n) {
      if (oldLines[i] === newLines[j]) {
        rows.push({
          type: 'equal',
          oldNo,
          newNo,
          text: oldLines[i],
        });
        i += 1;
        j += 1;
        oldNo += 1;
        newNo += 1;
      } else if (dp[i + 1][j] >= dp[i][j + 1]) {
        rows.push({
          type: 'remove',
          oldNo,
          newNo: '',
          text: oldLines[i],
        });
        i += 1;
        oldNo += 1;
      } else {
        rows.push({
          type: 'add',
          oldNo: '',
          newNo,
          text: newLines[j],
        });
        j += 1;
        newNo += 1;
      }
    }

    while (i < m) {
      rows.push({
        type: 'remove',
        oldNo,
        newNo: '',
        text: oldLines[i],
      });
      i += 1;
      oldNo += 1;
    }

    while (j < n) {
      rows.push({
        type: 'add',
        oldNo: '',
        newNo,
        text: newLines[j],
      });
      j += 1;
      newNo += 1;
    }

    return rows;
  };

  const buildChangeCards = (oldText = '', newText = '') => {
    const diffRows = buildUnifiedDiff(oldText, newText);
    const cards = [];

    let i = 0;
    while (i < diffRows.length) {
      const row = diffRows[i];

      if (row.type === 'equal') {
        i += 1;
        continue;
      }

      const next = diffRows[i + 1];

      if (row.type === 'remove' && next && next.type === 'add') {
        cards.push({
          kind: 'replace',
          oldNo: row.oldNo,
          newNo: next.newNo,
          oldText: row.text,
          newText: next.text,
        });
        i += 2;
        continue;
      }

      if (row.type === 'remove') {
        cards.push({
          kind: 'remove',
          oldNo: row.oldNo,
          text: row.text,
        });
        i += 1;
        continue;
      }

      if (row.type === 'add') {
        cards.push({
          kind: 'add',
          newNo: row.newNo,
          text: row.text,
        });
        i += 1;
        continue;
      }

      i += 1;
    }

    return cards;
  };

  const renderChangeSummary = (oldScript, newScript) => {
    const changeCards = buildChangeCards(oldScript, newScript);
    const hasChanges = changeCards.length > 0;

    if (!hasChanges) {
      return (
        <div style={styles.diffNoOpWarning}>
          The backend returned a no-op fix: <strong>old_script</strong> and <strong>new_script</strong> are identical.
          No actionable changes to display.
        </div>
      );
    }

    const visibleCards = changeCards.slice(0, 8);

    return (
      <div style={styles.changeSummaryList}>
        {visibleCards.map((card, idx) => (
          <div key={idx} style={styles.changeCard}>
            <div style={styles.changeCardHeader}>
              <div style={styles.changeTitleGroup}>
                <span
                  style={{
                    ...styles.changeBadge,
                    backgroundColor:
                      card.kind === 'replace'
                        ? 'rgba(37, 99, 235, 0.08)'
                        : card.kind === 'add'
                          ? 'rgba(22, 163, 74, 0.08)'
                          : 'rgba(239, 68, 68, 0.08)',
                    color:
                      card.kind === 'replace'
                        ? '#1D4ED8'
                        : card.kind === 'add'
                          ? '#15803D'
                          : '#B91C1C',
                    borderColor:
                      card.kind === 'replace'
                        ? 'rgba(37, 99, 235, 0.22)'
                        : card.kind === 'add'
                          ? 'rgba(22, 163, 74, 0.22)'
                          : 'rgba(239, 68, 68, 0.22)',
                  }}
                >
                  {card.kind === 'replace'
                    ? 'Updated'
                    : card.kind === 'add'
                      ? 'Added'
                      : 'Removed'}
                </span>

                <span style={styles.changeLineInfo}>
                  {card.kind === 'replace'
                    ? `Old ${card.oldNo} → New ${card.newNo}`
                    : card.kind === 'add'
                      ? `New ${card.newNo}`
                      : `Old ${card.oldNo}`}
                </span>
              </div>
            </div>

            {card.kind === 'replace' && (
              <div style={styles.changeBlock}>
                <div style={styles.changeOldLine}>
                  <span style={styles.diffSign}>−</span>
                  <span style={styles.diffTextMono}>{card.oldText}</span>
                </div>
                <div style={styles.changeNewLine}>
                  <span style={styles.diffSign}>+</span>
                  <span style={styles.diffTextMono}>{card.newText}</span>
                </div>
              </div>
            )}

            {card.kind === 'add' && (
              <div style={styles.changeNewLine}>
                <span style={styles.diffSign}>+</span>
                <span style={styles.diffTextMono}>{card.text}</span>
              </div>
            )}

            {card.kind === 'remove' && (
              <div style={styles.changeOldLine}>
                <span style={styles.diffSign}>−</span>
                <span style={styles.diffTextMono}>{card.text}</span>
              </div>
            )}
          </div>
        ))}

        {changeCards.length > visibleCards.length && (
          <div style={styles.changeHint}>
            Showing {visibleCards.length} of {changeCards.length} changed lines. The full before/after scripts are available below.
          </div>
        )}
      </div>
    );
  };

  const getActionAccentStyle = (severity = 'info') => {
    if (severity === 'danger') {
      return {
        backgroundColor: 'rgba(239, 68, 68, 0.10)',
        color: '#B91C1C',
        borderColor: 'rgba(239, 68, 68, 0.24)',
      };
    }
    if (severity === 'warning') {
      return {
        backgroundColor: 'rgba(245, 158, 11, 0.10)',
        color: '#B45309',
        borderColor: 'rgba(245, 158, 11, 0.24)',
      };
    }
    if (severity === 'success') {
      return {
        backgroundColor: 'rgba(22, 163, 74, 0.10)',
        color: '#15803D',
        borderColor: 'rgba(22, 163, 74, 0.24)',
      };
    }
    return {
      backgroundColor: 'rgba(37, 99, 235, 0.10)',
      color: '#1D4ED8',
      borderColor: 'rgba(37, 99, 235, 0.24)',
    };
  };

  const renderActionCard = (actionMeta) => {
    if (!actionMeta) return null;

    const targets = normalizeStringArray(actionMeta.targets ?? []);
    const buildNumbers = normalizeBuildNumberArray(actionMeta.build_numbers ?? []);
    const isBatch = targets.length > 1 || buildNumbers.length > 1;
    const accent = getActionAccentStyle(actionMeta.severity);

    const infoActionTypes = new Set([
      'whoami',
      'status_check',
      'queue_item',
      'list_jobs',
    ]);

    const titleBadgeText = actionMeta.requires_confirmation
      ? 'Confirmation required'
      : actionMeta.status === 'success'
        ? infoActionTypes.has(actionMeta.type)
          ? 'Information retrieved'
          : 'Action completed'
        : isBatch
          ? 'Batch action'
          : actionMeta.severity === 'danger'
            ? 'Destructive action'
            : actionMeta.severity === 'warning'
              ? 'Admin action'
              : 'Action detected';

    const confirmationText =
      actionMeta.confirmation_text ||
      'Confirmation text not available. Please reply with the requested confirmation phrase.';

    const chipStyle = {
      ...styles.actionChip,
      borderColor: accent.borderColor,
      color: accent.color,
      backgroundColor: accent.backgroundColor,
    };

    const renderChips = (items, label) => {
      if (!items || items.length === 0) return null;
      const visibleItems = items.slice(0, 8);
      const more = items.length > visibleItems.length ? ` +${items.length - visibleItems.length} more` : '';

      return (
        <div style={styles.actionListBox}>
          <div style={styles.actionListTitle}>{label}</div>
          <div style={styles.actionChipWrap}>
            {visibleItems.map((item, idx) => (
              <span key={idx} style={chipStyle}>
                {String(item)}
              </span>
            ))}
            {more && (
              <span style={{ ...styles.actionChip, ...styles.actionChipMore }}>
                {more}
              </span>
            )}
          </div>
        </div>
      );
    };

    return (
      <div
        style={{
          ...styles.actionCard,
          borderColor: accent.borderColor,
          background:
            actionMeta.severity === 'danger'
              ? 'linear-gradient(135deg, #FEF2F2 0%, #FFF7F7 100%)'
              : actionMeta.severity === 'warning'
                ? 'linear-gradient(135deg, #FFFBEB 0%, #FFFDF5 100%)'
                : actionMeta.severity === 'success'
                  ? 'linear-gradient(135deg, #F0FDF4 0%, #F8FFFA 100%)'
                  : 'linear-gradient(135deg, #EFF6FF 0%, #F8FAFF 100%)',
        }}
      >
        <div style={styles.actionHeaderRow}>
          <div style={styles.actionHeaderLeft}>
            <span style={{ ...styles.actionBadge, ...accent }}>
              {titleBadgeText}
            </span>

            {isBatch && (
              <span style={styles.actionBatchBadge}>
                {Math.max(targets.length, buildNumbers.length)} item(s)
              </span>
            )}
          </div>

          <span style={styles.actionLabel}>
            {actionMeta.label || 'Administrative action'}
          </span>
        </div>

        {actionMeta.target && (
          <div style={styles.actionTarget}>{actionMeta.target}</div>
        )}

        {renderChips(targets, 'Targets')}
        {renderChips(buildNumbers, 'Build numbers')}

        {actionMeta.requires_confirmation ? (
          <div style={styles.actionConfirmationBox}>
            <div style={styles.actionConfirmationTitle}>
              Please confirm before execution
            </div>
            <div style={styles.actionConfirmationText}>
              {confirmationText}
            </div>

            <div style={styles.actionConfirmationActions}>
              <button
                onClick={() => copyToClipboard(confirmationText)}
                style={styles.actionCopyButton}
              >
                Copy confirmation text
              </button>

              <button
                onClick={() => openConfirmationModal(actionMeta, confirmationText)}
                style={styles.actionSecondaryButton}
              >
                Open confirmation popup
              </button>

              <button
                onClick={() => insertTextIntoInput(confirmationText)}
                style={styles.actionSecondaryButton}
              >
                Put in input
              </button>
            </div>
          </div>
        ) : (
          <div style={styles.actionResultBox}>
            {actionMeta.status === 'success'
              ? infoActionTypes.has(actionMeta.type)
                ? 'Information retrieved successfully.'
                : 'The requested administrative action has been executed or scheduled successfully.'
              : 'Administrative action detected in the response.'}
          </div>
        )}
      </div>
    );
  };

  const renderContent = (content) => {
    if (!content) return null;

    const trimmed = String(content).trim();

    if (looksLikeJson(trimmed)) {
      const parsed = safeJsonParse(trimmed);
      if (parsed && typeof parsed === 'object') {
        if (typeof parsed.reply === 'string' && parsed.reply.trim()) {
          return <div style={styles.content}>{formatPlainReply(parsed.reply)}</div>;
        }

        return (
          <pre style={styles.codeBlock}>
            <code>{JSON.stringify(parsed, null, 2)}</code>
          </pre>
        );
      }
    }

    const isCodeOrJson =
      trimmed.startsWith('```') ||
      (trimmed.startsWith('{') && trimmed.endsWith('}')) ||
      (trimmed.startsWith('[') && trimmed.endsWith(']'));

    if (isCodeOrJson) {
      return (
        <pre style={styles.codeBlock}>
          <code>{normalizeCode(trimmed)}</code>
        </pre>
      );
    }

    return <div style={styles.content}>{formatPlainReply(content)}</div>;
  };

  const applyFix = async (fix) => {
    if (!fix || !fix.job_name || !fix.script_type || !fix.new_script) {
      alert('Missing fix information (job_name, script_type or new_script).');
      return;
    }

    if (scriptsAreEffectivelyEqual(fix.old_script, fix.new_script)) {
      alert('The proposed fix is a no-op: old_script and new_script are identical.');
      return;
    }

    const confirmMsg =
      `You are about to update the Jenkins job:\n\n` +
      `Job: ${fix.job_name}\n` +
      `Script type: ${fix.script_type}\n\n` +
      `The existing script will be replaced by the proposed fixed version and a new build will be triggered.\n\n` +
      `Are you sure you want to continue?`;

    const ok = window.confirm(confirmMsg);
    if (!ok) return;

    try {
      const res = await axios.post(`${API_BASE_URL}/apply-fix`, {
        job_name: fix.job_name,
        script_type: fix.script_type,
        old_script: fix.old_script || '',
        new_script: fix.new_script || '',
        auto_trigger: true,
      });

      setMessages((prev) => [
        ...prev,
        {
          role: 'ai',
          content: `Apply-fix result: ${res.data.status} - ${res.data.message}`,
          time: formatTime(),
        },
      ]);
    } catch (err) {
      console.error('Apply-fix failed:', err?.response?.data || err.message || err);
      setMessages((prev) => [
        ...prev,
        {
          role: 'error',
          content: `Failed to apply the fix on Jenkins: ${err?.response?.data?.detail || err?.message || 'Unknown error'}`,
          time: formatTime(),
        },
      ]);
    }
  };

  const handleInputKeyDown = (e) => {
    if (e.key === 'Enter' && !e.shiftKey) {
      e.preventDefault();
      sendMessage();
    }
  };

  const normalizeCatalogTool = (tool) => ({
    name: typeof tool?.name === 'string' ? tool.name : 'unknown_tool',
    description: typeof tool?.description === 'string' ? tool.description : '',
    arguments: tool?.arguments ?? tool?.inputSchema ?? tool?.input_schema ?? null,
    internal: Boolean(tool?.internal),
  });

  const buildFallbackCatalogGroups = (rawTools = []) => {
    const normalized = (Array.isArray(rawTools) ? rawTools : []).map(normalizeCatalogTool);

    const byName = (names) => normalized.filter((t) => names.includes(t.name));
    const remaining = normalized.filter(
      (t) =>
        !['getStatus', 'whoAmI', 'getJobs', 'getQueueItem'].includes(t.name) &&
        ![
          'getBuildLog',
          'getBuild',
          'getBuildChangeSets',
          'getJob',
          'getTestResults',
          'getJobScm',
          'getBuildScm',
          'findJobsWithScmUrl',
          'searchBuildLog',
          'getReplayScripts',
        ].includes(t.name) &&
        !t.internal
    );

    const internal = normalized.filter((t) => t.internal);
    const groups = [
      {
        title: 'Information tools',
        tools: byName(['getStatus', 'whoAmI', 'getJobs', 'getQueueItem']),
      },
      {
        title: 'Evidence and debugging tools',
        tools: byName([
          'getBuildLog',
          'getBuild',
          'getBuildChangeSets',
          'getJob',
          'getTestResults',
          'getJobScm',
          'getBuildScm',
          'findJobsWithScmUrl',
          'searchBuildLog',
          'getReplayScripts',
        ]),
      },
      {
        title: 'Administrative tools',
        tools: internal,
      },
    ];

    if (remaining.length) {
      groups.push({
        title: 'Other MCP tools',
        tools: remaining,
      });
    }

    return groups;
  };

  const openToolsCatalog = async () => {
    const requestKey = `${Date.now()}:${llmProvider}`;
    lastToolsCatalogRequestRef.current = requestKey;

    setToolsCatalog({
      open: true,
      loading: true,
      error: '',
      data: null,
    });

    try {
      const res = await axios.get(`${API_BASE_URL}/mcp-tools`);
      if (lastToolsCatalogRequestRef.current !== requestKey) return;

      setToolsCatalog({
        open: true,
        loading: false,
        error: '',
        data: res.data || null,
      });
    } catch (err) {
      if (lastToolsCatalogRequestRef.current !== requestKey) return;
      setToolsCatalog({
        open: true,
        loading: false,
        error: err?.response?.data?.detail || err?.message || 'Failed to load tools catalog.',
        data: null,
      });
    }
  };

  const renderToolsCatalog = () => {
    if (!toolsCatalog.open) return null;

    const payload = toolsCatalog.data || {};
    const rawTools = Array.isArray(payload.raw_tools) ? payload.raw_tools : [];
    const groups =
      Array.isArray(payload.groups) && payload.groups.length > 0
        ? payload.groups
        : buildFallbackCatalogGroups(rawTools);
    const toolCount = typeof payload.tool_count === 'number'
      ? payload.tool_count
      : rawTools.length || 0;
    const source = payload.source || 'backend';
    const generatedAt = payload.generated_at || '';
    const catalogWarning = payload.warning || '';

    return (
      <div style={styles.confirmationOverlay} onClick={() => setToolsCatalog((p) => ({ ...p, open: false }))}>
        <div style={styles.toolsModal} onClick={(e) => e.stopPropagation()}>
          <div style={styles.confirmationHeader}>
            <div>
              <div style={styles.confirmationTitle}>MCP Tool Catalog</div>
              <div style={styles.confirmationSubtitle}>
                {toolsCatalog.loading
                  ? 'Loading available tools...'
                  : `${toolCount} tools • source: ${source}${generatedAt ? ` • ${generatedAt}` : ''}`}
              </div>
            </div>

            <button
              onClick={() => setToolsCatalog((p) => ({ ...p, open: false }))}
              style={styles.viewerButton}
              title="Close"
            >
              <X size={16} />
            </button>
          </div>

          <div style={styles.toolsBody}>
            {toolsCatalog.loading && (
              <div style={styles.toolsEmptyState}>Loading tools catalog...</div>
            )}

            {!toolsCatalog.loading && toolsCatalog.error && (
              <div style={styles.toolsErrorBox}>{toolsCatalog.error}</div>
            )}

            {!toolsCatalog.loading && !toolsCatalog.error && catalogWarning && (
              <div style={styles.toolsErrorBox}>{catalogWarning}</div>
            )}

            {!toolsCatalog.loading && !toolsCatalog.error && groups.length === 0 && (
              <div style={styles.toolsEmptyState}>No tools available.</div>
            )}

            {!toolsCatalog.loading && !toolsCatalog.error && groups.map((group, groupIdx) => (
              <div key={groupIdx} style={styles.toolsGroupCard}>
                <div style={styles.toolsGroupHeaderRow}>
                  <div style={styles.toolsGroupTitle}>{group.title || 'Tools'}</div>
                  <div style={styles.toolsGroupMeta}>{Array.isArray(group.tools) ? group.tools.length : 0} item(s)</div>
                </div>

                <div style={styles.toolsGrid}>
                  {(group.tools || []).map((tool, idx) => (
                    <div key={idx} style={styles.toolCard}>
                      <div style={styles.toolCardTopRow}>
                        <div style={styles.toolName}>{tool.name || 'unknown_tool'}</div>
                        <span
                          style={{
                            ...styles.toolBadge,
                            backgroundColor: tool.internal ? 'rgba(37, 99, 235, 0.10)' : 'rgba(22, 163, 74, 0.10)',
                            color: tool.internal ? '#1D4ED8' : '#15803D',
                            borderColor: tool.internal ? 'rgba(37, 99, 235, 0.22)' : 'rgba(22, 163, 74, 0.22)',
                          }}
                        >
                          {tool.internal ? 'Internal' : 'MCP'}
                        </span>
                      </div>

                      {tool.description && (
                        <div style={styles.toolDescription}>{tool.description}</div>
                      )}

                      {tool.arguments && (
                        <div style={styles.toolSchemaBox}>
                          <div style={styles.toolSchemaLabel}>Arguments</div>
                          <pre style={styles.toolSchemaPre}>
                            <code>
                              {typeof tool.arguments === 'string'
                                ? tool.arguments
                                : JSON.stringify(tool.arguments, null, 2)}
                            </code>
                          </pre>
                        </div>
                      )}
                    </div>
                  ))}
                </div>
              </div>
            ))}
          </div>

          <div style={styles.confirmationFooter}>
            <button
              onClick={() => copyToClipboard(JSON.stringify(payload, null, 2))}
              style={styles.confirmationSecondaryButton}
            >
              Copy catalog JSON
            </button>
            <button
              onClick={() => setToolsCatalog((p) => ({ ...p, open: false }))}
              style={styles.confirmationTertiaryButton}
            >
              Close
            </button>
          </div>
        </div>
      </div>
    );
  };

  const renderStChatGPTModal = () => {
    if (!stChatGPTConfig.open) return null;

    return (
      <div
        style={styles.confirmationOverlay}
        onClick={() => closeStChatGPTConfigModal(true)}
      >
        <div
          style={styles.stChatGPTModal}
          onClick={(e) => e.stopPropagation()}
        >
          <div style={styles.confirmationHeader}>
            <div>
              <div style={styles.confirmationTitle}>ST ChatGPT REST API</div>
              <div style={styles.confirmationSubtitle}>
                La configuration est sauvegardée localement côté backend, pas dans .env.
              </div>
            </div>

            <button
              onClick={() => closeStChatGPTConfigModal(true)}
              style={styles.viewerButton}
              title="Close"
            >
              <X size={16} />
            </button>
          </div>

          <div style={styles.stChatGPTBody}>
            {stChatGPTConfig.loading && (
              <div style={styles.stChatGPTInfoBox}>
                Chargement de la configuration locale ST ChatGPT...
              </div>
            )}

            {!stChatGPTConfig.loading && stChatGPTConfig.error && (
              <div style={styles.stChatGPTErrBox}>
                {stChatGPTConfig.error}
              </div>
            )}

            <div style={styles.stChatGPTInfoRow}>
              <span style={styles.stChatGPTStatusBadge}>
                {stChatGPTConfig.configured ? 'Configuration détectée' : 'Configuration requise'}
              </span>

              {stChatGPTConfig.apiKeyMasked && (
                <span style={styles.stChatGPTMaskedKey}>
                  Clé locale: {stChatGPTConfig.apiKeyMasked}
                </span>
              )}
            </div>

            <div style={styles.stChatGPTFormGrid}>
              <label style={styles.stChatGPTField}>
                <span style={styles.stChatGPTLabel}>ST ChatGPT API Key</span>
                <input
                  type="password"
                  value={stChatGPTConfig.data.api_key}
                  onChange={(e) => updateStChatGPTConfigField('api_key', e.target.value)}
                  style={styles.stChatGPTInput}
                  placeholder="Laisser vide pour conserver la clé sauvegardée"
                  autoComplete="off"
                />
              </label>

              <label style={styles.stChatGPTField}>
                <span style={styles.stChatGPTLabel}>Base URL</span>
                <input
                  type="text"
                  value={stChatGPTConfig.data.base_url}
                  onChange={(e) => updateStChatGPTConfigField('base_url', e.target.value)}
                  style={styles.stChatGPTInput}
                  placeholder={STCHATGPT_DEFAULT_BASE_URL}
                />
              </label>

              <label style={styles.stChatGPTField}>
                <span style={styles.stChatGPTLabel}>Client App Name</span>
                <input
                  type="text"
                  value={stChatGPTConfig.data.client_app_name}
                  onChange={(e) => updateStChatGPTConfigField('client_app_name', e.target.value)}
                  style={styles.stChatGPTInput}
                  placeholder={STCHATGPT_DEFAULT_CLIENT_APP_NAME}
                />
              </label>

              <label style={styles.stChatGPTField}>
                <span style={styles.stChatGPTLabel}>Persona</span>
                <input
                  type="text"
                  value={stChatGPTConfig.data.persona}
                  onChange={(e) => updateStChatGPTConfigField('persona', e.target.value)}
                  style={styles.stChatGPTInput}
                  placeholder={STCHATGPT_DEFAULT_PERSONA}
                />
              </label>

              <label style={styles.stChatGPTField}>
                <span style={styles.stChatGPTLabel}>Remote User</span>
                <input
                  type="text"
                  value={stChatGPTConfig.data.remote_user}
                  onChange={(e) => updateStChatGPTConfigField('remote_user', e.target.value)}
                  style={styles.stChatGPTInput}
                  placeholder="john.smith@st.com"
                />
              </label>

              <label style={styles.stChatGPTField}>
                <span style={styles.stChatGPTLabel}>Reasoning Effort</span>
                <select
                  value={stChatGPTConfig.data.reasoning_effort}
                  onChange={(e) => updateStChatGPTConfigField('reasoning_effort', e.target.value)}
                  style={styles.stChatGPTInput}
                >
                  <option value="none">none</option>
                  <option value="low">low</option>
                  <option value="medium">medium</option>
                  <option value="high">high</option>
                </select>
              </label>
            </div>

            <div style={styles.stChatGptHint}>
              La clé est écrite uniquement dans <code>backend/app/runtime/stchatgpt_runtime.json</code>.
            </div>
          </div>

          <div style={styles.confirmationFooter}>
            <button
              onClick={saveStChatGPTConfig}
              disabled={stChatGPTConfig.loading || stChatGPTConfig.saving}
              style={{
                ...styles.confirmationPrimaryButton,
                opacity: stChatGPTConfig.loading || stChatGPTConfig.saving ? 0.6 : 1,
                cursor: stChatGPTConfig.loading || stChatGPTConfig.saving ? 'not-allowed' : 'pointer',
              }}
            >
              {stChatGPTConfig.saving ? 'Saving...' : 'Save configuration'}
            </button>

            <button
              onClick={() => closeStChatGPTConfigModal(true)}
              style={styles.confirmationTertiaryButton}
            >
              Cancel
            </button>
          </div>
        </div>
      </div>
    );
  };

  const renderConfirmationModal = () => {
    if (!confirmationModal.open || !confirmationModal.action) return null;

    const action = confirmationModal.action;
    const targets = normalizeStringArray(action.targets ?? []);
    const buildNumbers = normalizeBuildNumberArray(action.build_numbers ?? []);
    const accent = getActionAccentStyle(action.severity);

    const isBatch = targets.length > 1 || buildNumbers.length > 1;
    const titleText = action.label || 'Confirm action';
    const headerText = action.requires_confirmation
      ? 'Confirmation required'
      : action.status === 'success'
        ? 'Action completed'
        : 'Action details';

    return (
      <div style={styles.confirmationOverlay} onClick={closeConfirmationModal}>
        <div style={styles.confirmationModal} onClick={(e) => e.stopPropagation()}>
          <div style={styles.confirmationHeader}>
            <div>
              <div style={styles.confirmationTitle}>{titleText}</div>
              <div style={styles.confirmationSubtitle}>{headerText}</div>
            </div>

            <button
              onClick={closeConfirmationModal}
              style={styles.viewerButton}
              title="Close"
            >
              <X size={16} />
            </button>
          </div>

          <div style={styles.confirmationBody}>
            <div style={styles.confirmationBadgeRow}>
              <span style={{ ...styles.actionBadge, ...accent }}>
                {action.requires_confirmation
                  ? 'Destructive action'
                  : action.status === 'success'
                    ? 'Action executed'
                    : 'Action detected'}
              </span>

              {isBatch && (
                <span style={styles.actionBatchBadge}>
                  {Math.max(targets.length, buildNumbers.length)} item(s)
                </span>
              )}
            </div>

            {action.target && (
              <div style={styles.confirmationTargetBox}>
                <div style={styles.actionListTitle}>Target</div>
                <div style={styles.confirmationTargetText}>{action.target}</div>
              </div>
            )}

            {targets.length > 0 && (
              <div style={styles.confirmationTargetBox}>
                <div style={styles.actionListTitle}>Targets</div>
                <div style={styles.actionChipWrap}>
                  {targets.map((t, idx) => (
                    <span key={idx} style={{ ...styles.actionChip, ...accent }}>
                      {t}
                    </span>
                  ))}
                </div>
              </div>
            )}

            {buildNumbers.length > 0 && (
              <div style={styles.confirmationTargetBox}>
                <div style={styles.actionListTitle}>Build numbers</div>
                <div style={styles.actionChipWrap}>
                  {buildNumbers.map((b, idx) => (
                    <span key={idx} style={{ ...styles.actionChip, ...accent }}>
                      {String(b)}
                    </span>
                  ))}
                </div>
              </div>
            )}

            <div style={styles.confirmationMessageBox}>
              <div style={styles.confirmationMessageLabel}>Confirmation text</div>
              <pre style={styles.confirmationTextPre}>
                <code>{action.confirmation_text || 'No confirmation text available.'}</code>
              </pre>
            </div>

            {confirmationModal.sourceMessage && (
              <div style={styles.confirmationMessageBox}>
                <div style={styles.confirmationMessageLabel}>Assistant message</div>
                <div style={styles.confirmationAssistantText}>
                  {confirmationModal.sourceMessage}
                </div>
              </div>
            )}
          </div>

          <div style={styles.confirmationFooter}>
            <button
              onClick={handleConfirmationModalSend}
              disabled={!action.confirmation_text}
              style={{
                ...styles.confirmationPrimaryButton,
                opacity: action.confirmation_text ? 1 : 0.45,
                cursor: action.confirmation_text ? 'pointer' : 'not-allowed',
              }}
            >
              Send confirmation
            </button>

            <button
              onClick={handleConfirmationModalPutInInput}
              disabled={!action.confirmation_text}
              style={{
                ...styles.confirmationSecondaryButton,
                opacity: action.confirmation_text ? 1 : 0.45,
                cursor: action.confirmation_text ? 'pointer' : 'not-allowed',
              }}
            >
              Put in input
            </button>

            <button
              onClick={() => copyToClipboard(action.confirmation_text || '')}
              disabled={!action.confirmation_text}
              style={{
                ...styles.confirmationSecondaryButton,
                opacity: action.confirmation_text ? 1 : 0.45,
                cursor: action.confirmation_text ? 'pointer' : 'not-allowed',
              }}
            >
              Copy text
            </button>

            <button
              onClick={closeConfirmationModal}
              style={styles.confirmationTertiaryButton}
            >
              Cancel
            </button>
          </div>
        </div>
      </div>
    );
  };

  const sendMessageText = async (messageToSend, { clearInput = true } = {}) => {
    const trimmed = String(messageToSend || '').trim();
    if (!trimmed || loading) return;

    if (llmProvider === 'openai' || llmProvider === 'stchatgpt') {
      if (!stChatGPTConfig.loaded) {
        await openStChatGPTConfigModal();
        return;
      }

      if (!stChatGPTConfig.configured) {
        previousProviderRef.current = llmProvider;
        await openStChatGPTConfigModal();
        setStChatGPTConfig((prev) => ({
          ...prev,
          error: 'Veuillez saisir et sauvegarder la configuration ST ChatGPT avant de lancer l’inférence.',
        }));
        return;
      }
    }

    setMessages((prev) => [
      ...prev,
      {
        role: 'user',
        content: trimmed,
        time: formatTime(),
      },
    ]);

    if (clearInput) {
      setInput('');
    }

    setLoading(true);

    try {
      const res = await axios.post(`${API_BASE_URL}/chat`, {
        message: trimmed,
        provider: llmProvider,
      });

      const { reply, proposed_fix, action } = extractStructuredPayload(res.data);

      setMessages((prev) => [
        ...prev,
        {
          role: 'ai',
          content: reply,
          proposed_fix: proposed_fix || null,
          action: action || null,
          provider: res.data?.provider || llmProvider,
          time: formatTime(),
        },
      ]);
    } catch (err) {
      console.error('Chat request failed:', err?.response?.data || err.message || err);
      const detail =
        err?.response?.data?.detail ||
        err?.response?.data?.message ||
        err?.message ||
        'Unknown error';
      setMessages((prev) => [
        ...prev,
        {
          role: 'error',
          content: `Connection error with Jenkins AI server: ${detail}`,
          time: formatTime(),
        },
      ]);
    } finally {
      setLoading(false);
    }
  };

  const sendMessage = async () => {
    await sendMessageText(input.trim(), { clearInput: true });
  };

  const handleConfirmationModalSend = async () => {
    const confText = confirmationModal.action?.confirmation_text || '';
    if (!confText) return;
    closeConfirmationModal();
    await sendMessageText(confText, { clearInput: false });
  };

  const handleConfirmationModalPutInInput = () => {
    const confText = confirmationModal.action?.confirmation_text || '';
    if (!confText) return;
    closeConfirmationModal();
    insertTextIntoInput(confText);
  };

  const renderToolsCatalogButton = () => null;

  useEffect(() => {
    loadStChatGPTConfig();
  }, []);

  return (
    <div style={styles.page}>
      <div style={styles.appShell}>
        <header style={styles.header}>
          <div style={styles.headerContent} className="header-content">
            <div style={styles.headerLeft}>
              <div style={styles.logoCircle}>
                <Activity size={18} color="#fff" />
              </div>
              <h1 style={styles.title}>
                ST Jenkins <span style={styles.titleMuted}>AI Assistant</span>
              </h1>
            </div>

            <div style={styles.headerRight} className="header-right">
              <div style={styles.providerSwitch} className="provider-switch">
                <label htmlFor="llm-provider" style={styles.providerLabel}>
                  LLM Mode
                </label>
                <select
                  id="llm-provider"
                  value={llmProvider}
                  onChange={(e) => handleProviderChange(e.target.value)}
                  style={styles.providerSelect}
                >
                  <option value="auto">Auto</option>
                  <option value="ollama">Local (Ollama)</option>
                  <option value="openai">Cloud (ST ChatGPT)</option>
                  <option value="stchatgpt">Cloud (ST ChatGPT alias)</option>
                </select>
              </div>

              <div style={styles.statusBadge}>
                <div style={styles.statusDot} />
                <span style={styles.statusText}>{getProviderLabel()}</span>
              </div>

              <button
                onClick={openToolsCatalog}
                style={styles.toolsButton}
                title="View MCP tool catalog"
              >
                MCP Tools
              </button>
            </div>
          </div>
        </header>

        <main ref={scrollRef} style={styles.main} className="chat-scroll">
          <div style={styles.chatWindow} className="chat-window">
            {messages.length === 0 && (
              <div className="fade-in-up" style={styles.welcomeContainer}>
                <div style={styles.welcomeIconWrapper}>
                  <Terminal size={36} color="#00205B" />
                </div>
                <h2 style={styles.welcomeTitle}>How can I help you?</h2>
                <p style={styles.welcomeText}>
                  Query nodes, analyze build logs, inspect Groovy pipelines, or manage Jenkins jobs in real time.
                </p>
              </div>
            )}

            {messages.map((m, i) => {
              const proposedFix = m?.proposed_fix || null;
              const actionMeta = m?.action || null;
              const hasDetectedIssues =
                Array.isArray(proposedFix?.detected_issues) &&
                proposedFix.detected_issues.length > 0;
              const rootCause = proposedFix?.root_cause || '';
              const analysis = proposedFix?.analysis || '';
              const hasMeaningfulDiff = proposedFix ? proposedFix.has_real_diff !== false : false;

              return (
                <div
                  key={i}
                  className="fade-in-up"
                  style={m.role === 'user' ? styles.userRow : styles.aiRow}
                >
                  <div style={m.role === 'user' ? styles.userAvatar : styles.aiAvatar}>
                    {m.role === 'user' ? (
                      <User size={16} color="#fff" />
                    ) : (
                      <Bot size={18} color="#00205B" />
                    )}
                  </div>

                  <div
                    style={
                      m.role === 'user'
                        ? styles.userBubble
                        : m.role === 'error'
                          ? styles.errorBubble
                          : styles.aiBubble
                    }
                  >
                    {renderContent(m.content)}

                    {m.role === 'ai' && actionMeta && renderActionCard(actionMeta)}

                    {m.role === 'ai' && proposedFix && (
                      <div style={styles.fixCard}>
                        <div style={styles.fixHeaderRow} className="fix-header-row">
                          <div style={styles.fixTitleGroup}>
                            <span style={styles.fixTitle}>Proposed fix</span>
                            <span style={styles.jobBadge}>{proposedFix.job_name}</span>
                          </div>

                          <span
                            style={{
                              ...styles.scriptTypeBadge,
                              background:
                                proposedFix.script_type === 'bash'
                                  ? 'rgba(22, 163, 74, 0.08)'
                                  : 'rgba(37, 99, 235, 0.08)',
                              color:
                                proposedFix.script_type === 'bash'
                                  ? '#15803D'
                                  : '#1D4ED8',
                              borderColor:
                                proposedFix.script_type === 'bash'
                                  ? 'rgba(22, 163, 74, 0.28)'
                                  : 'rgba(37, 99, 235, 0.28)',
                            }}
                          >
                            {proposedFix.script_type === 'bash'
                              ? 'Shell script'
                              : 'Groovy pipeline'}
                          </span>
                        </div>

                        <div style={styles.fixExplanation}>
                          {proposedFix.explanation}
                        </div>

                        {rootCause && (
                          <div style={styles.rootCauseBox}>
                            <div style={styles.sectionLabel}>Root cause</div>
                            <div style={styles.sectionText}>{rootCause}</div>
                          </div>
                        )}

                        {analysis && !rootCause && (
                          <div style={styles.rootCauseBox}>
                            <div style={styles.sectionLabel}>Analysis</div>
                            <div style={styles.sectionText}>{analysis}</div>
                          </div>
                        )}

                        {hasDetectedIssues && (
                          <div style={styles.issueBox}>
                            <div style={styles.sectionLabel}>
                              Additional issues found in the script
                            </div>
                            <ul style={styles.issueList}>
                              {proposedFix.detected_issues.map((issue, idx) => (
                                <li key={idx} style={styles.issueItem}>
                                  {issue}
                                </li>
                              ))}
                            </ul>
                          </div>
                        )}

                        <div style={styles.diffBox}>
                          <div style={styles.sectionLabel}>Changed lines summary</div>
                          {hasMeaningfulDiff ? (
                            renderChangeSummary(
                              proposedFix.old_script,
                              proposedFix.new_script
                            )
                          ) : (
                            <div style={styles.diffNoOpWarning}>
                              The backend returned a no-op fix: <strong>old_script</strong> and <strong>new_script</strong> are identical.
                              No actionable changes to display.
                            </div>
                          )}
                        </div>

                        <div style={styles.codeColumns} className="code-columns">
                          <div style={styles.codeColumn}>
                            <div style={styles.codeHeaderRow}>
                              <div
                                style={{
                                  ...styles.codeTitleChip,
                                  backgroundColor: 'rgba(239, 68, 68, 0.08)',
                                  color: '#B91C1C',
                                }}
                              >
                                Before
                              </div>

                              <div style={styles.codeActions}>
                                <button
                                  onClick={() => copyToClipboard(proposedFix.old_script)}
                                  style={styles.iconButton}
                                  title="Copy before script"
                                >
                                  <Copy size={14} />
                                </button>

                                <button
                                  onClick={() => openViewer('Before', proposedFix.old_script)}
                                  style={styles.iconButton}
                                  title="Open before script full-screen"
                                >
                                  <Expand size={14} />
                                </button>
                              </div>
                            </div>

                            <pre style={{ ...styles.codeBlock, ...styles.beforeCodeBlock }}>
                              <code>{proposedFix.old_script || ''}</code>
                            </pre>
                          </div>

                          <div style={styles.codeColumn}>
                            <div style={styles.codeHeaderRow}>
                              <div
                                style={{
                                  ...styles.codeTitleChip,
                                  backgroundColor: 'rgba(22, 163, 74, 0.08)',
                                  color: '#15803D',
                                }}
                              >
                                After (proposed)
                              </div>

                              <div style={styles.codeActions}>
                                <button
                                  onClick={() => copyToClipboard(proposedFix.new_script)}
                                  style={styles.iconButton}
                                  title="Copy after script"
                                >
                                  <Copy size={14} />
                                </button>

                                <button
                                  onClick={() => openViewer('After (proposed)', proposedFix.new_script)}
                                  style={styles.iconButton}
                                  title="Open after script full-screen"
                                >
                                  <Expand size={14} />
                                </button>
                              </div>
                            </div>

                            <pre style={{ ...styles.codeBlock, ...styles.afterCodeBlock }}>
                              <code>{proposedFix.new_script || ''}</code>
                            </pre>
                          </div>
                        </div>

                        <div style={styles.fixFooter} className="fix-footer">
                          <button
                            onClick={() => applyFix(proposedFix)}
                            disabled={!hasMeaningfulDiff}
                            style={{
                              ...styles.applyButton,
                              opacity: hasMeaningfulDiff ? 1 : 0.45,
                              cursor: hasMeaningfulDiff ? 'pointer' : 'not-allowed',
                            }}
                          >
                            Apply this fix and rerun Jenkins job
                          </button>

                          <span style={styles.fixHint} className="fix-hint">
                            {hasMeaningfulDiff
                              ? 'The pipeline will be updated and a new build will be triggered after your confirmation.'
                              : 'This fix has no actual script change. Please retry to get a real correction.'}
                          </span>
                        </div>
                      </div>
                    )}

                    <div style={m.role === 'user' ? styles.userTime : styles.aiTime}>
                      {m.time}
                    </div>
                  </div>
                </div>
              );
            })}

            {loading && (
              <div className="fade-in-up" style={styles.aiRow}>
                <div style={styles.aiAvatar}>
                  <Bot size={18} color="#00205B" />
                </div>
                <div style={styles.loadingBubble}>
                  <span className="dot-flashing" />
                  <span>{getLoadingLabel()}</span>
                </div>
              </div>
            )}
          </div>
        </main>

        <footer style={styles.footer} className="footer-shell">
          <div style={styles.footerInner}>
            <div style={styles.inputShell} className="input-shell">
              <textarea
                ref={inputRef}
                className="chat-input"
                style={styles.input}
                value={input}
                onChange={(e) => setInput(e.target.value)}
                onKeyDown={handleInputKeyDown}
                placeholder="Ask your question about Jenkins..."
                rows={1}
              />

              <button
                className="send-button"
                onClick={sendMessage}
                style={{
                  ...styles.sendBtn,
                  opacity: loading || !input.trim() ? 0.45 : 1,
                  cursor: loading || !input.trim() ? 'not-allowed' : 'pointer',
                }}
                disabled={loading || !input.trim()}
              >
                <Send size={18} />
              </button>
            </div>

            <p style={styles.footerNote}>STMicroelectronics - PFE AI Ops 2026</p>
          </div>
        </footer>
      </div>

      {viewer.open && (
        <div style={styles.viewerOverlay} onClick={closeViewer}>
          <div style={styles.viewerModal} onClick={(e) => e.stopPropagation()}>
            <div style={styles.viewerHeader}>
              <div>
                <div style={styles.viewerTitle}>{viewer.title}</div>
                <div style={styles.viewerSubtitle}>Full script view</div>
              </div>

              <div style={styles.viewerActions}>
                <button
                  onClick={() => copyToClipboard(viewer.content)}
                  style={styles.viewerButton}
                  title="Copy script"
                >
                  <Copy size={16} />
                </button>

                <button
                  onClick={closeViewer}
                  style={styles.viewerButton}
                  title="Close"
                >
                  <X size={16} />
                </button>
              </div>
            </div>

            <pre style={styles.viewerCode}>
              <code>{viewer.content || ''}</code>
            </pre>
          </div>
        </div>
      )}

      {renderConfirmationModal()}
      {renderToolsCatalog()}
      {renderStChatGPTModal()}

      <style>{`
        * { box-sizing: border-box; }

        html, body, #root {
          height: 100%;
          margin: 0;
          width: 100%;
        }

        body {
          background: linear-gradient(180deg, #F5F8FC 0%, #EEF3F9 100%);
          overflow: hidden;
        }

        .fade-in-up {
          animation: fadeInUp 0.35s cubic-bezier(0.16, 1, 0.3, 1) forwards;
        }

        @keyframes fadeInUp {
          from { opacity: 0; transform: translateY(14px); }
          to { opacity: 1; transform: translateY(0); }
        }

        .dot-flashing {
          position: relative;
          width: 7px;
          height: 7px;
          border-radius: 50%;
          background-color: #00205B;
          animation: dot-flashing 1s infinite linear alternate;
          margin-right: 14px;
          display: inline-block;
          flex-shrink: 0;
        }

        @keyframes dot-flashing {
          0% { opacity: 1; transform: scale(1); }
          50% { opacity: 0.45; transform: scale(0.88); }
          100% { opacity: 0.2; transform: scale(0.78); }
        }

        ::-webkit-scrollbar { width: 8px; height: 8px; }
        ::-webkit-scrollbar-track { background: transparent; }
        ::-webkit-scrollbar-thumb { background: #CBD5E1; border-radius: 10px; }
        ::-webkit-scrollbar-thumb:hover { background: #94A3B8; }

        .chat-input:focus {
          outline: none;
        }

        .input-shell:focus-within {
          border-color: #00205B !important;
          box-shadow: 0 14px 34px rgba(0, 32, 91, 0.12) !important;
          transform: translateY(-1px);
        }

        .send-button {
          transition: all 0.2s ease;
        }

        .send-button:not(:disabled):hover {
          transform: translateY(-1px) scale(1.03);
          background: #001540 !important;
        }

        .chat-scroll {
          scroll-behavior: smooth;
        }

        .iconButton:hover,
        .viewerButton:hover,
        .actionCopyButton:hover,
        .actionSecondaryButton:hover,
        .confirmationPrimaryButton:hover,
        .confirmationSecondaryButton:hover,
        .confirmationTertiaryButton:hover {
          transform: translateY(-1px);
        }

        @media (max-width: 1100px) {
          .code-columns {
            grid-template-columns: 1fr !important;
          }

          .fix-footer {
            flex-direction: column;
            align-items: flex-start;
          }

          .fix-hint {
            text-align: left !important;
          }
        }

        @media (max-width: 768px) {
          .header-content {
            flex-direction: column;
            align-items: flex-start;
            gap: 10px;
          }

          .chat-window {
            padding: 24px 12px 32px !important;
            gap: 24px !important;
          }

          .footer-shell {
            padding: 16px 12px 12px !important;
          }

          .welcome-container {
            padding: 48px 12px !important;
          }

          .header-right {
            width: 100%;
            justify-content: space-between;
          }

          .provider-switch {
            flex: 1;
            min-width: 0;
          }

          .provider-switch select {
            width: 100%;
          }
        }
      `}</style>
    </div>
  );
};

const styles = {
  page: {
    minHeight: '100vh',
    width: '100vw',
    display: 'flex',
    justifyContent: 'center',
    alignItems: 'stretch',
    background: 'linear-gradient(180deg, #F5F8FC 0%, #EEF3F9 100%)',
    overflow: 'hidden',
  },
  appShell: {
    width: 'min(100vw, 1600px)',
    minHeight: '100vh',
    display: 'flex',
    flexDirection: 'column',
    backgroundColor: 'rgba(255,255,255,0.55)',
    borderLeft: '1px solid rgba(226, 232, 240, 0.7)',
    borderRight: '1px solid rgba(226, 232, 240, 0.7)',
  },
  header: {
    backgroundColor: 'rgba(255, 255, 255, 0.88)',
    backdropFilter: 'blur(14px)',
    borderBottom: '1px solid rgba(226, 232, 240, 0.9)',
    padding: '0 24px',
    height: '72px',
    display: 'flex',
    alignItems: 'center',
    flexShrink: 0,
  },
  headerContent: {
    width: '100%',
    margin: '0 auto',
    display: 'flex',
    justifyContent: 'space-between',
    alignItems: 'center',
    gap: '16px',
  },
  headerLeft: {
    display: 'flex',
    alignItems: 'center',
    gap: '12px',
    minWidth: 0,
  },
  headerRight: {
    display: 'flex',
    alignItems: 'center',
    gap: '12px',
    flexWrap: 'wrap',
    justifyContent: 'flex-end',
  },
  providerSwitch: {
    display: 'flex',
    alignItems: 'center',
    gap: '8px',
    padding: '7px 12px',
    borderRadius: '999px',
    backgroundColor: '#F8FAFC',
    border: '1px solid #D8E1EA',
    boxShadow: '0 6px 14px rgba(15, 23, 42, 0.04)',
  },
  providerLabel: {
    fontSize: '0.76rem',
    fontWeight: 800,
    color: '#334155',
    whiteSpace: 'nowrap',
    textTransform: 'uppercase',
    letterSpacing: '0.03em',
  },
  providerSelect: {
    border: '1px solid #CBD5E1',
    background: '#fff',
    color: '#0F172A',
    borderRadius: '999px',
    padding: '6px 10px',
    fontSize: '0.82rem',
    fontWeight: 700,
    outline: 'none',
    cursor: 'pointer',
  },
  logoCircle: {
    background: 'linear-gradient(135deg, #00205B 0%, #123A7A 100%)',
    width: '34px',
    height: '34px',
    borderRadius: '10px',
    display: 'flex',
    alignItems: 'center',
    justifyContent: 'center',
    boxShadow: '0 8px 18px rgba(15, 23, 42, 0.22)',
    flexShrink: 0,
  },
  title: {
    margin: 0,
    fontSize: '1.1rem',
    color: '#0F172A',
    letterSpacing: '-0.02em',
    fontWeight: 700,
    whiteSpace: 'nowrap',
  },
  titleMuted: {
    fontWeight: 500,
    color: '#64748B',
  },
  statusBadge: {
    display: 'flex',
    alignItems: 'center',
    gap: '8px',
    padding: '7px 12px',
    backgroundColor: '#EEF2FF',
    border: '1px solid #DDE3FF',
    borderRadius: '999px',
    fontSize: '0.78rem',
    color: '#4338CA',
    whiteSpace: 'nowrap',
  },
  statusDot: {
    width: 8,
    height: 8,
    backgroundColor: '#10B981',
    borderRadius: '50%',
    boxShadow: '0 0 0 3px rgba(16, 185, 129, 0.16)',
    flexShrink: 0,
  },
  statusText: {
    fontWeight: 600,
  },
  main: {
    flex: 1,
    minHeight: 0,
    overflowY: 'auto',
    display: 'flex',
    justifyContent: 'center',
  },
  chatWindow: {
    width: '100%',
    maxWidth: '1320px',
    margin: '0 auto',
    padding: '36px 24px 44px',
    display: 'flex',
    flexDirection: 'column',
    gap: '30px',
  },
  welcomeContainer: {
    textAlign: 'center',
    padding: '84px 20px',
    display: 'flex',
    flexDirection: 'column',
    alignItems: 'center',
    gap: '16px',
  },
  welcomeIconWrapper: {
    background: 'linear-gradient(135deg, #FFFFFF 0%, #EFF6FF 100%)',
    padding: '20px',
    borderRadius: '24px',
    boxShadow: '0 12px 30px rgba(15, 23, 42, 0.08)',
    border: '1px solid rgba(226, 232, 240, 0.9)',
  },
  welcomeTitle: {
    fontSize: '1.8rem',
    fontWeight: 800,
    color: '#0F172A',
    margin: 0,
    letterSpacing: '-0.03em',
  },
  welcomeText: {
    color: '#64748B',
    maxWidth: '520px',
    margin: 0,
    fontSize: '1.03rem',
    lineHeight: '1.7',
  },
  userRow: {
    display: 'flex',
    flexDirection: 'row-reverse',
    gap: '14px',
    alignSelf: 'flex-end',
    maxWidth: '92%',
    minWidth: 0,
  },
  aiRow: {
    display: 'flex',
    gap: '14px',
    alignSelf: 'flex-start',
    maxWidth: '92%',
    minWidth: 0,
  },
  userAvatar: {
    width: '34px',
    height: '34px',
    borderRadius: '50%',
    background: 'linear-gradient(135deg, #00205B 0%, #123A7A 100%)',
    display: 'flex',
    alignItems: 'center',
    justifyContent: 'center',
    flexShrink: 0,
    boxShadow: '0 8px 18px rgba(15, 23, 42, 0.22)',
  },
  aiAvatar: {
    width: '34px',
    height: '34px',
    borderRadius: '10px',
    backgroundColor: '#fff',
    display: 'flex',
    alignItems: 'center',
    justifyContent: 'center',
    border: '1px solid #E2E8F0',
    flexShrink: 0,
    boxShadow: '0 6px 14px rgba(15, 23, 42, 0.08)',
  },
  userBubble: {
    background: 'linear-gradient(135deg, #00205B 0%, #123A7A 100%)',
    color: '#F8FAFC',
    padding: '17px 20px',
    borderRadius: '20px 20px 4px 20px',
    boxShadow: '0 10px 24px rgba(15, 23, 42, 0.18)',
    fontSize: '0.96rem',
    lineHeight: '1.7',
    textAlign: 'left',
    wordBreak: 'break-word',
    overflowWrap: 'anywhere',
    minWidth: 0,
  },
  aiBubble: {
    backgroundColor: '#ffffff',
    color: '#1E293B',
    padding: '17px 20px',
    borderRadius: '20px 20px 20px 4px',
    boxShadow: '0 8px 20px rgba(15, 23, 42, 0.07)',
    border: '1px solid rgba(226, 232, 240, 0.95)',
    fontSize: '0.96rem',
    lineHeight: '1.75',
    textAlign: 'left',
    wordBreak: 'break-word',
    overflowWrap: 'anywhere',
    minWidth: 0,
  },
  loadingBubble: {
    backgroundColor: '#ffffff',
    padding: '16px 20px',
    borderRadius: '20px 20px 20px 4px',
    border: '1px solid #E2E8F0',
    fontSize: '0.95rem',
    color: '#64748B',
    display: 'flex',
    alignItems: 'center',
    boxShadow: '0 6px 16px rgba(15, 23, 42, 0.05)',
  },
  errorBubble: {
    backgroundColor: '#FEF2F2',
    color: '#991B1B',
    padding: '16px 20px',
    borderRadius: '20px 20px 20px 4px',
    border: '1px solid #FCA5A5',
    textAlign: 'left',
    wordBreak: 'break-word',
    overflowWrap: 'anywhere',
  },
  content: {
    whiteSpace: 'pre-wrap',
    marginBottom: '10px',
  },
  codeBlock: {
    background: 'linear-gradient(180deg, #F8FAFC 0%, #EEF2F7 100%)',
    color: '#0F172A',
    padding: '18px 20px',
    borderRadius: '16px',
    fontFamily: '"JetBrains Mono", "Fira Code", "Consolas", monospace',
    fontSize: '0.9rem',
    lineHeight: '1.65',
    overflowX: 'auto',
    overflowY: 'auto',
    maxWidth: '100%',
    maxHeight: '520px',
    minHeight: '220px',
    margin: '10px 0',
    whiteSpace: 'pre',
    wordBreak: 'normal',
    overflowWrap: 'normal',
    border: '1px solid #D8E1EA',
    boxShadow: '0 8px 18px rgba(15, 23, 42, 0.08)',
    tabSize: 2,
  },
  beforeCodeBlock: {
    borderLeft: '4px solid #EF4444',
  },
  afterCodeBlock: {
    borderLeft: '4px solid #22C55E',
  },
  fixCard: {
    marginTop: '14px',
    marginBottom: '4px',
    padding: '18px',
    borderRadius: '18px',
    border: '1px solid #E2E8F0',
    background: 'linear-gradient(135deg, #F8FAFC 0%, #EEF6FF 100%)',
    boxShadow: '0 12px 24px rgba(15, 23, 42, 0.06)',
    overflow: 'hidden',
  },
  fixHeaderRow: {
    display: 'flex',
    justifyContent: 'space-between',
    alignItems: 'center',
    gap: '12px',
    marginBottom: '10px',
  },
  fixTitleGroup: {
    display: 'flex',
    alignItems: 'center',
    gap: '8px',
    flexWrap: 'wrap',
  },
  fixTitle: {
    fontSize: '0.92rem',
    fontWeight: 700,
    color: '#0F172A',
  },
  jobBadge: {
    fontSize: '0.72rem',
    padding: '4px 9px',
    borderRadius: '999px',
    backgroundColor: '#E0F2FE',
    color: '#0369A1',
    border: '1px solid rgba(56, 189, 248, 0.35)',
    fontWeight: 600,
  },
  scriptTypeBadge: {
    fontSize: '0.72rem',
    padding: '4px 10px',
    borderRadius: '999px',
    borderWidth: 1,
    borderStyle: 'solid',
    fontWeight: 700,
    whiteSpace: 'nowrap',
  },
  fixExplanation: {
    fontSize: '0.88rem',
    color: '#0F172A',
    marginTop: '4px',
    marginBottom: '12px',
    lineHeight: '1.65',
  },
  rootCauseBox: {
    marginBottom: '12px',
    padding: '12px 14px',
    borderRadius: '14px',
    backgroundColor: '#FFFFFF',
    border: '1px solid #E2E8F0',
  },
  issueBox: {
    marginBottom: '12px',
    padding: '12px 14px',
    borderRadius: '14px',
    backgroundColor: '#FFFFFF',
    border: '1px solid #E2E8F0',
  },
  diffBox: {
    marginBottom: '12px',
    padding: '12px 14px',
    borderRadius: '14px',
    backgroundColor: '#FFFFFF',
    border: '1px solid #E2E8F0',
  },
  diffNoOpWarning: {
    marginTop: '8px',
    padding: '12px 14px',
    borderRadius: '12px',
    backgroundColor: '#FFFBEB',
    border: '1px solid #F59E0B',
    color: '#92400E',
    fontSize: '0.88rem',
    lineHeight: '1.6',
  },
  sectionLabel: {
    fontSize: '0.78rem',
    fontWeight: 700,
    color: '#334155',
    marginBottom: '8px',
    textTransform: 'uppercase',
    letterSpacing: '0.03em',
  },
  sectionText: {
    fontSize: '0.88rem',
    lineHeight: '1.65',
    color: '#0F172A',
    whiteSpace: 'pre-wrap',
  },
  issueList: {
    margin: 0,
    paddingLeft: '18px',
    color: '#0F172A',
  },
  issueItem: {
    fontSize: '0.88rem',
    lineHeight: '1.6',
    marginBottom: '6px',
  },
  changeSummaryList: {
    display: 'flex',
    flexDirection: 'column',
    gap: '10px',
    marginTop: '8px',
  },
  changeCard: {
    borderRadius: '12px',
    border: '1px solid #E2E8F0',
    backgroundColor: '#FFFFFF',
    padding: '10px 12px',
  },
  changeCardHeader: {
    display: 'flex',
    justifyContent: 'space-between',
    alignItems: 'center',
    gap: '10px',
    marginBottom: '8px',
  },
  changeTitleGroup: {
    display: 'flex',
    alignItems: 'center',
    gap: '8px',
    flexWrap: 'wrap',
  },
  changeBadge: {
    fontSize: '0.72rem',
    padding: '3px 8px',
    borderRadius: '999px',
    borderWidth: 1,
    borderStyle: 'solid',
    fontWeight: 700,
  },
  changeLineInfo: {
    fontSize: '0.76rem',
    color: '#64748B',
    fontWeight: 600,
  },
  changeBlock: {
    display: 'flex',
    flexDirection: 'column',
    gap: '6px',
  },
  changeOldLine: {
    display: 'flex',
    alignItems: 'flex-start',
    gap: '8px',
    padding: '8px 10px',
    borderRadius: '10px',
    backgroundColor: '#FEF2F2',
    border: '1px solid rgba(239, 68, 68, 0.18)',
    color: '#991B1B',
  },
  changeNewLine: {
    display: 'flex',
    alignItems: 'flex-start',
    gap: '8px',
    padding: '8px 10px',
    borderRadius: '10px',
    backgroundColor: '#F0FDF4',
    border: '1px solid rgba(22, 163, 74, 0.18)',
    color: '#166534',
  },
  diffSign: {
    flexShrink: 0,
    width: '18px',
    textAlign: 'center',
    fontWeight: 800,
  },
  diffTextMono: {
    whiteSpace: 'pre-wrap',
    wordBreak: 'break-word',
    overflowWrap: 'anywhere',
    fontFamily: '"JetBrains Mono", "Fira Code", "Consolas", monospace',
    fontSize: '0.82rem',
    lineHeight: '1.5',
  },
  changeHint: {
    fontSize: '0.78rem',
    color: '#64748B',
    marginTop: '2px',
  },
  fixFooter: {
    marginTop: '4px',
    display: 'flex',
    alignItems: 'center',
    justifyContent: 'space-between',
    gap: '12px',
    flexWrap: 'wrap',
  },
  applyButton: {
    padding: '10px 16px',
    borderRadius: '999px',
    border: 'none',
    background: 'linear-gradient(135deg, #059669 0%, #10B981 100%)',
    color: '#fff',
    fontSize: '0.86rem',
    fontWeight: 700,
    cursor: 'pointer',
    boxShadow: '0 8px 18px rgba(5, 150, 105, 0.26)',
    display: 'inline-flex',
    alignItems: 'center',
    gap: '6px',
    transition: 'transform 0.2s ease, box-shadow 0.2s ease',
  },
  fixHint: {
    fontSize: '0.74rem',
    color: '#64748B',
    flex: 1,
    minWidth: '220px',
    textAlign: 'right',
    lineHeight: '1.5',
  },
  userTime: {
    fontSize: '0.72rem',
    marginTop: '8px',
    color: '#94A3B8',
    textAlign: 'right',
  },
  aiTime: {
    fontSize: '0.72rem',
    marginTop: '8px',
    color: '#94A3B8',
    textAlign: 'left',
  },
  footer: {
    backgroundColor: 'rgba(255, 255, 255, 0.88)',
    backdropFilter: 'blur(14px)',
    borderTop: '1px solid rgba(226, 232, 240, 0.9)',
    padding: '20px 24px 16px 24px',
    flexShrink: 0,
  },
  footerInner: {
    width: '100%',
    margin: '0 auto',
  },
  inputShell: {
    position: 'relative',
    background: 'rgba(255, 255, 255, 0.96)',
    border: '1px solid rgba(226, 232, 240, 0.96)',
    borderRadius: '28px',
    boxShadow: '0 12px 30px rgba(15, 23, 42, 0.08)',
    overflow: 'hidden',
    transition: 'all 0.2s ease',
  },
  input: {
    width: '100%',
    minHeight: '60px',
    maxHeight: '180px',
    border: 'none',
    outline: 'none',
    resize: 'none',
    padding: '18px 72px 18px 20px',
    fontSize: '0.98rem',
    lineHeight: '1.55',
    color: '#0F172A',
    backgroundColor: 'transparent',
    fontFamily: 'inherit',
  },
  sendBtn: {
    position: 'absolute',
    right: '10px',
    bottom: '10px',
    backgroundColor: '#00205B',
    color: '#fff',
    border: 'none',
    width: '44px',
    height: '44px',
    borderRadius: '50%',
    display: 'flex',
    alignItems: 'center',
    justifyContent: 'center',
    cursor: 'pointer',
    transition: 'all 0.2s ease',
    boxShadow: '0 10px 22px rgba(0, 32, 91, 0.22)',
  },
  footerNote: {
    textAlign: 'center',
    fontSize: '0.75rem',
    color: '#94A3B8',
    marginTop: '14px',
    fontWeight: 500,
    letterSpacing: '0.01em',
  },
  viewerOverlay: {
    position: 'fixed',
    inset: 0,
    backgroundColor: 'rgba(15, 23, 42, 0.72)',
    backdropFilter: 'blur(6px)',
    display: 'flex',
    alignItems: 'center',
    justifyContent: 'center',
    padding: '20px',
    zIndex: 9999,
  },
  viewerModal: {
    width: 'min(1200px, 96vw)',
    height: 'min(88vh, 900px)',
    background: '#fff',
    borderRadius: '20px',
    boxShadow: '0 20px 60px rgba(0,0,0,0.35)',
    display: 'flex',
    flexDirection: 'column',
    overflow: 'hidden',
    border: '1px solid rgba(226,232,240,0.9)',
  },
  viewerHeader: {
    padding: '18px 20px',
    borderBottom: '1px solid #E2E8F0',
    display: 'flex',
    justifyContent: 'space-between',
    alignItems: 'center',
    gap: '16px',
    background: 'linear-gradient(180deg, #FFFFFF 0%, #F8FAFC 100%)',
  },
  viewerTitle: {
    fontSize: '1rem',
    fontWeight: 700,
    color: '#0F172A',
  },
  viewerSubtitle: {
    fontSize: '0.8rem',
    color: '#64748B',
    marginTop: '2px',
  },
  viewerActions: {
    display: 'flex',
    alignItems: 'center',
    gap: '8px',
  },
  viewerButton: {
    width: '36px',
    height: '36px',
    borderRadius: '10px',
    border: '1px solid #D8E1EA',
    background: '#fff',
    color: '#334155',
    display: 'flex',
    alignItems: 'center',
    justifyContent: 'center',
    cursor: 'pointer',
  },
  viewerCode: {
    flex: 1,
    margin: 0,
    padding: '20px',
    overflow: 'auto',
    background: 'linear-gradient(180deg, #F8FAFC 0%, #EEF2F7 100%)',
    color: '#0F172A',
    fontFamily: '"JetBrains Mono", "Fira Code", "Consolas", monospace',
    fontSize: '0.9rem',
    lineHeight: '1.7',
    whiteSpace: 'pre',
    wordBreak: 'normal',
    overflowWrap: 'normal',
  },
  actionCard: {
    marginTop: '10px',
    marginBottom: '12px',
    padding: '14px',
    borderRadius: '16px',
    border: '1px solid #E2E8F0',
    boxShadow: '0 8px 18px rgba(15, 23, 42, 0.05)',
  },
  actionHeaderRow: {
    display: 'flex',
    alignItems: 'center',
    justifyContent: 'space-between',
    gap: '10px',
    marginBottom: '8px',
    flexWrap: 'wrap',
  },
  actionHeaderLeft: {
    display: 'flex',
    alignItems: 'center',
    gap: '8px',
    flexWrap: 'wrap',
  },
  actionBadge: {
    fontSize: '0.72rem',
    padding: '4px 10px',
    borderRadius: '999px',
    border: '1px solid transparent',
    fontWeight: 800,
    letterSpacing: '0.02em',
    whiteSpace: 'nowrap',
  },
  actionBatchBadge: {
    fontSize: '0.72rem',
    padding: '4px 10px',
    borderRadius: '999px',
    backgroundColor: 'rgba(15, 23, 42, 0.06)',
    color: '#334155',
    border: '1px solid rgba(15, 23, 42, 0.10)',
    fontWeight: 700,
  },
  actionLabel: {
    fontSize: '0.88rem',
    fontWeight: 700,
    color: '#0F172A',
    lineHeight: '1.4',
    flex: 1,
    minWidth: '160px',
    textAlign: 'right',
  },
  actionTarget: {
    fontSize: '0.86rem',
    color: '#334155',
    lineHeight: '1.6',
    marginBottom: '10px',
    whiteSpace: 'pre-wrap',
    wordBreak: 'break-word',
  },
  actionListBox: {
    marginBottom: '10px',
    padding: '10px 12px',
    borderRadius: '14px',
    backgroundColor: '#FFFFFF',
    border: '1px solid #E2E8F0',
  },
  actionListTitle: {
    fontSize: '0.76rem',
    fontWeight: 800,
    color: '#334155',
    marginBottom: '8px',
    textTransform: 'uppercase',
    letterSpacing: '0.03em',
  },
  actionChipWrap: {
    display: 'flex',
    flexWrap: 'wrap',
    gap: '8px',
  },
  actionChip: {
    fontSize: '0.78rem',
    padding: '5px 10px',
    borderRadius: '999px',
    border: '1px solid transparent',
    fontWeight: 700,
    lineHeight: '1.2',
    whiteSpace: 'nowrap',
  },
  actionChipMore: {
    backgroundColor: 'rgba(100, 116, 139, 0.12)',
    color: '#475569',
    borderColor: 'rgba(100, 116, 139, 0.18)',
  },
  actionConfirmationBox: {
    borderRadius: '14px',
    border: '1px solid rgba(245, 158, 11, 0.28)',
    backgroundColor: '#FFFDF4',
    padding: '12px',
  },
  actionConfirmationTitle: {
    fontSize: '0.78rem',
    fontWeight: 900,
    textTransform: 'uppercase',
    letterSpacing: '0.04em',
    color: '#92400E',
    marginBottom: '8px',
  },
  actionConfirmationText: {
    fontSize: '0.88rem',
    lineHeight: '1.7',
    color: '#78350F',
    backgroundColor: '#FFFFFF',
    border: '1px solid rgba(245, 158, 11, 0.18)',
    borderRadius: '12px',
    padding: '10px 12px',
    marginBottom: '10px',
    whiteSpace: 'pre-wrap',
    wordBreak: 'break-word',
  },
  actionConfirmationActions: {
    display: 'flex',
    gap: '8px',
    flexWrap: 'wrap',
    alignItems: 'center',
  },
  actionCopyButton: {
    border: '1px solid rgba(245, 158, 11, 0.30)',
    backgroundColor: '#FFFFFF',
    color: '#B45309',
    borderRadius: '999px',
    padding: '8px 12px',
    fontSize: '0.8rem',
    fontWeight: 700,
    cursor: 'pointer',
    transition: 'all 0.2s ease',
    boxShadow: '0 4px 10px rgba(15, 23, 42, 0.04)',
  },
  actionSecondaryButton: {
    border: '1px solid rgba(37, 99, 235, 0.22)',
    backgroundColor: '#FFFFFF',
    color: '#1D4ED8',
    borderRadius: '999px',
    padding: '8px 12px',
    fontSize: '0.8rem',
    fontWeight: 700,
    cursor: 'pointer',
    transition: 'all 0.2s ease',
    boxShadow: '0 4px 10px rgba(15, 23, 42, 0.04)',
  },
  actionResultBox: {
    borderRadius: '14px',
    border: '1px solid rgba(37, 99, 235, 0.16)',
    backgroundColor: '#FFFFFF',
    padding: '10px 12px',
    fontSize: '0.88rem',
    color: '#1E293B',
    lineHeight: '1.6',
  },
  confirmationOverlay: {
    position: 'fixed',
    inset: 0,
    backgroundColor: 'rgba(15, 23, 42, 0.72)',
    backdropFilter: 'blur(6px)',
    display: 'flex',
    alignItems: 'center',
    justifyContent: 'center',
    padding: '20px',
    zIndex: 10000,
  },
  confirmationModal: {
    width: 'min(760px, 96vw)',
    maxHeight: '90vh',
    background: '#fff',
    borderRadius: '22px',
    boxShadow: '0 24px 70px rgba(0,0,0,0.38)',
    display: 'flex',
    flexDirection: 'column',
    overflow: 'hidden',
    border: '1px solid rgba(226,232,240,0.95)',
  },
  confirmationHeader: {
    padding: '18px 20px',
    borderBottom: '1px solid #E2E8F0',
    display: 'flex',
    justifyContent: 'space-between',
    alignItems: 'center',
    gap: '16px',
    background: 'linear-gradient(180deg, #FFFFFF 0%, #F8FAFC 100%)',
  },
  confirmationTitle: {
    fontSize: '1rem',
    fontWeight: 800,
    color: '#0F172A',
  },
  confirmationSubtitle: {
    fontSize: '0.8rem',
    color: '#64748B',
    marginTop: '2px',
  },
  confirmationBody: {
    padding: '18px 20px',
    overflow: 'auto',
    display: 'flex',
    flexDirection: 'column',
    gap: '12px',
    background: 'linear-gradient(180deg, #FFFFFF 0%, #FAFBFD 100%)',
  },
  confirmationBadgeRow: {
    display: 'flex',
    flexWrap: 'wrap',
    gap: '8px',
    alignItems: 'center',
  },
  confirmationTargetBox: {
    marginTop: '2px',
    padding: '12px 14px',
    borderRadius: '14px',
    backgroundColor: '#FFFFFF',
    border: '1px solid #E2E8F0',
  },
  confirmationTargetText: {
    fontSize: '0.9rem',
    lineHeight: '1.7',
    color: '#0F172A',
    whiteSpace: 'pre-wrap',
    wordBreak: 'break-word',
  },
  confirmationMessageBox: {
    padding: '12px 14px',
    borderRadius: '14px',
    backgroundColor: '#FFFFFF',
    border: '1px solid #E2E8F0',
  },
  confirmationMessageLabel: {
    fontSize: '0.76rem',
    fontWeight: 800,
    color: '#334155',
    marginBottom: '8px',
    textTransform: 'uppercase',
    letterSpacing: '0.03em',
  },
  confirmationTextPre: {
    margin: 0,
    padding: '12px',
    borderRadius: '12px',
    backgroundColor: '#FFFBEB',
    color: '#78350F',
    border: '1px solid rgba(245, 158, 11, 0.18)',
    fontFamily: '"JetBrains Mono", "Fira Code", "Consolas", monospace',
    fontSize: '0.85rem',
    lineHeight: '1.6',
    whiteSpace: 'pre-wrap',
    wordBreak: 'break-word',
  },
  confirmationAssistantText: {
    fontSize: '0.88rem',
    lineHeight: '1.65',
    color: '#334155',
    whiteSpace: 'pre-wrap',
  },
  confirmationFooter: {
    padding: '16px 20px 20px 20px',
    borderTop: '1px solid #E2E8F0',
    display: 'flex',
    alignItems: 'center',
    justifyContent: 'flex-end',
    gap: '10px',
    flexWrap: 'wrap',
    background: '#fff',
  },
  confirmationPrimaryButton: {
    border: 'none',
    background: 'linear-gradient(135deg, #059669 0%, #10B981 100%)',
    color: '#fff',
    borderRadius: '999px',
    padding: '10px 16px',
    fontSize: '0.86rem',
    fontWeight: 800,
    cursor: 'pointer',
    boxShadow: '0 8px 20px rgba(5, 150, 105, 0.22)',
  },
  confirmationSecondaryButton: {
    border: '1px solid rgba(37, 99, 235, 0.22)',
    backgroundColor: '#fff',
    color: '#1D4ED8',
    borderRadius: '999px',
    padding: '10px 16px',
    fontSize: '0.86rem',
    fontWeight: 800,
    cursor: 'pointer',
    boxShadow: '0 6px 16px rgba(15, 23, 42, 0.05)',
  },
  confirmationTertiaryButton: {
    border: '1px solid #D8E1EA',
    backgroundColor: '#fff',
    color: '#334155',
    borderRadius: '999px',
    padding: '10px 16px',
    fontSize: '0.86rem',
    fontWeight: 800,
    cursor: 'pointer',
    boxShadow: '0 6px 16px rgba(15, 23, 42, 0.05)',
  },
  codeColumns: {
    display: 'grid',
    gridTemplateColumns: '1fr 1fr',
    gap: '14px',
  },
  codeColumn: {
    minWidth: 0,
  },
  codeHeaderRow: {
    display: 'flex',
    justifyContent: 'space-between',
    alignItems: 'center',
    gap: '10px',
    marginBottom: '10px',
  },
  codeActions: {
    display: 'flex',
    gap: '8px',
    alignItems: 'center',
  },
  codeTitleChip: {
    fontSize: '0.75rem',
    fontWeight: 800,
    padding: '5px 10px',
    borderRadius: '999px',
    border: '1px solid rgba(15, 23, 42, 0.08)',
  },
  iconButton: {
    width: '32px',
    height: '32px',
    borderRadius: '10px',
    border: '1px solid #D8E1EA',
    background: '#fff',
    color: '#334155',
    display: 'flex',
    alignItems: 'center',
    justifyContent: 'center',
    cursor: 'pointer',
  },

  // NEW styles
  toolsButton: {
    border: '1px solid rgba(37, 99, 235, 0.20)',
    backgroundColor: '#FFFFFF',
    color: '#1D4ED8',
    borderRadius: '999px',
    padding: '9px 14px',
    fontSize: '0.82rem',
    fontWeight: 800,
    cursor: 'pointer',
    boxShadow: '0 6px 14px rgba(15, 23, 42, 0.04)',
    transition: 'all 0.2s ease',
  },
  toolsModal: {
    width: 'min(980px, 96vw)',
    height: 'min(88vh, 920px)',
    background: '#fff',
    borderRadius: '22px',
    boxShadow: '0 24px 70px rgba(0,0,0,0.38)',
    display: 'flex',
    flexDirection: 'column',
    overflow: 'hidden',
    border: '1px solid rgba(226,232,240,0.95)',
  },
  toolsBody: {
    padding: '18px 20px',
    overflow: 'auto',
    display: 'flex',
    flexDirection: 'column',
    gap: '16px',
    background: 'linear-gradient(180deg, #FFFFFF 0%, #FAFBFD 100%)',
  },
  toolsEmptyState: {
    border: '1px dashed #CBD5E1',
    background: '#F8FAFC',
    borderRadius: '16px',
    padding: '18px',
    color: '#64748B',
    fontSize: '0.92rem',
  },
  toolsErrorBox: {
    border: '1px solid rgba(239, 68, 68, 0.22)',
    background: '#FEF2F2',
    color: '#991B1B',
    borderRadius: '16px',
    padding: '16px',
    fontSize: '0.92rem',
    whiteSpace: 'pre-wrap',
  },
  toolsGroupCard: {
    border: '1px solid #E2E8F0',
    background: '#FFFFFF',
    borderRadius: '18px',
    padding: '14px',
    boxShadow: '0 8px 18px rgba(15, 23, 42, 0.04)',
  },
  toolsGroupHeaderRow: {
    display: 'flex',
    justifyContent: 'space-between',
    alignItems: 'center',
    gap: '10px',
    marginBottom: '12px',
  },
  toolsGroupTitle: {
    fontSize: '0.95rem',
    fontWeight: 800,
    color: '#0F172A',
  },
  toolsGroupMeta: {
    fontSize: '0.78rem',
    color: '#64748B',
    fontWeight: 600,
  },
  toolsGrid: {
    display: 'grid',
    gridTemplateColumns: 'repeat(auto-fit, minmax(260px, 1fr))',
    gap: '12px',
  },
  toolCard: {
    border: '1px solid #E2E8F0',
    background: 'linear-gradient(180deg, #FFFFFF 0%, #F8FAFC 100%)',
    borderRadius: '16px',
    padding: '12px',
  },
  toolCardTopRow: {
    display: 'flex',
    justifyContent: 'space-between',
    alignItems: 'flex-start',
    gap: '10px',
    marginBottom: '8px',
  },
  toolName: {
    fontSize: '0.9rem',
    fontWeight: 800,
    color: '#0F172A',
    wordBreak: 'break-word',
  },
  toolBadge: {
    fontSize: '0.68rem',
    padding: '4px 8px',
    borderRadius: '999px',
    border: '1px solid transparent',
    fontWeight: 800,
    whiteSpace: 'nowrap',
    flexShrink: 0,
  },
  toolDescription: {
    fontSize: '0.84rem',
    color: '#334155',
    lineHeight: '1.6',
    marginBottom: '10px',
    whiteSpace: 'pre-wrap',
  },
  toolSchemaBox: {
    border: '1px solid #E2E8F0',
    background: '#fff',
    borderRadius: '12px',
    padding: '10px',
  },
  toolSchemaLabel: {
    fontSize: '0.72rem',
    fontWeight: 800,
    color: '#334155',
    marginBottom: '8px',
    textTransform: 'uppercase',
    letterSpacing: '0.03em',
  },
  toolSchemaPre: {
    margin: 0,
    padding: 0,
    whiteSpace: 'pre-wrap',
    wordBreak: 'break-word',
    fontFamily: '"JetBrains Mono", "Fira Code", "Consolas", monospace',
    fontSize: '0.76rem',
    lineHeight: '1.55',
    color: '#0F172A',
  },

  // ST ChatGPT modal styles
  stChatGPTModal: {
    width: 'min(980px, 96vw)',
    maxHeight: '90vh',
    background: '#fff',
    borderRadius: '22px',
    boxShadow: '0 24px 70px rgba(0,0,0,0.38)',
    display: 'flex',
    flexDirection: 'column',
    overflow: 'hidden',
    border: '1px solid rgba(226,232,240,0.95)',
  },
  stChatGPTBody: {
    padding: '18px 20px',
    overflow: 'auto',
    display: 'flex',
    flexDirection: 'column',
    gap: '14px',
    background: 'linear-gradient(180deg, #FFFFFF 0%, #FAFBFD 100%)',
  },
  stChatGPTInfoRow: {
    display: 'flex',
    flexWrap: 'wrap',
    gap: '10px',
    alignItems: 'center',
  },
  stChatGPTStatusBadge: {
    fontSize: '0.72rem',
    padding: '5px 10px',
    borderRadius: '999px',
    backgroundColor: 'rgba(37, 99, 235, 0.10)',
    color: '#1D4ED8',
    border: '1px solid rgba(37, 99, 235, 0.22)',
    fontWeight: 800,
  },
  stChatGPTMaskedKey: {
    fontSize: '0.72rem',
    padding: '5px 10px',
    borderRadius: '999px',
    backgroundColor: 'rgba(22, 163, 74, 0.10)',
    color: '#15803D',
    border: '1px solid rgba(22, 163, 74, 0.22)',
    fontWeight: 800,
  },
  stChatGPTInfoBox: {
    border: '1px solid #CBD5E1',
    background: '#F8FAFC',
    borderRadius: '14px',
    padding: '12px 14px',
    color: '#334155',
    fontSize: '0.9rem',
    lineHeight: '1.6',
  },
  stChatGPTErrBox: {
    border: '1px solid rgba(239, 68, 68, 0.22)',
    background: '#FEF2F2',
    color: '#991B1B',
    borderRadius: '14px',
    padding: '12px 14px',
    fontSize: '0.9rem',
    lineHeight: '1.6',
    whiteSpace: 'pre-wrap',
  },
  stChatGPTFormGrid: {
    display: 'grid',
    gridTemplateColumns: 'repeat(auto-fit, minmax(280px, 1fr))',
    gap: '12px',
  },
  stChatGPTField: {
    display: 'flex',
    flexDirection: 'column',
    gap: '7px',
  },
  stChatGPTLabel: {
    fontSize: '0.76rem',
    fontWeight: 800,
    color: '#334155',
    textTransform: 'uppercase',
    letterSpacing: '0.03em',
  },
  stChatGPTInput: {
    border: '1px solid #CBD5E1',
    background: '#fff',
    color: '#0F172A',
    borderRadius: '14px',
    padding: '11px 12px',
    fontSize: '0.92rem',
    fontWeight: 600,
    outline: 'none',
    width: '100%',
    transition: 'all 0.2s ease',
  },
  stChatGptHint: {
    fontSize: '0.82rem',
    color: '#64748B',
    lineHeight: '1.65',
    background: '#F8FAFC',
    border: '1px dashed #CBD5E1',
    borderRadius: '14px',
    padding: '12px 14px',
  },
};

export default App;