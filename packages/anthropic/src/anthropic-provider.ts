import {
  InvalidArgumentError,
  NoSuchModelError,
  type Experimental_BatchV4 as BatchV4,
  type Experimental_EvaluationModelV4 as EvaluationModelV4,
  type FilesV4,
  type LanguageModelV4,
  type ProviderV4,
  type SkillsV4,
} from '@ai-sdk/provider';
import {
  generateId,
  loadApiKey,
  loadOptionalSetting,
  normalizeHeaders,
  validateBaseURL,
  withoutTrailingSlash,
  withUserAgentSuffix,
  type FetchFunction,
} from '@ai-sdk/provider-utils';
import { Experimental_EvaluationLanguageModel as EvaluationLanguageModel } from '@ai-sdk/provider-utils/experimental-evaluation';
import {
  ANTHROPIC_OAUTH_BETA,
  AnthropicFederationTokenProvider,
  hasFederationEnvironment,
  withFederationRetry,
  type AnthropicFederationSettings,
} from './anthropic-federation';
import { AnthropicFiles } from './anthropic-files';
import { AnthropicLanguageModel } from './anthropic-language-model';
import { AnthropicBatch } from './anthropic-batch';
import type { AnthropicModelId } from './anthropic-language-model-options';
import { anthropicTools } from './anthropic-tools';
import { mergeAnthropicBetas } from './merge-anthropic-betas';
import { AnthropicSkills } from './skills/anthropic-skills';
import { VERSION } from './version';

const ANTHROPIC_API_URL = 'https://api.anthropic.com';
const ANTHROPIC_API_VERSIONED_URL = `${ANTHROPIC_API_URL}/v1`;

function normalizeBaseURL(baseURL: string | undefined): string | undefined {
  const baseURLWithoutTrailingSlash = withoutTrailingSlash(
    validateBaseURL(baseURL),
  );

  return baseURLWithoutTrailingSlash === ANTHROPIC_API_URL
    ? ANTHROPIC_API_VERSIONED_URL
    : baseURLWithoutTrailingSlash;
}

export interface AnthropicProvider extends ProviderV4 {
  /**
   * Creates a model for text generation.
   */
  (modelId: AnthropicModelId): LanguageModelV4;

  /**
   * Creates a model for text generation.
   */
  languageModel(modelId: AnthropicModelId): LanguageModelV4;

  chat(modelId: AnthropicModelId): LanguageModelV4;

  messages(modelId: AnthropicModelId): LanguageModelV4;

  /** Creates an experimental Choice/Score/Boolean evaluation model using Messages. */
  evaluationModel(modelId: AnthropicModelId): EvaluationModelV4;

  experimental_batch(): BatchV4<{ text: AnthropicModelId }>;

  /**
   * @deprecated Use `embeddingModel` instead.
   */
  textEmbeddingModel(modelId: string): never;

  files(): FilesV4;

  /**
   * Returns a SkillsV4 interface for uploading skills to Anthropic.
   */
  skills(): SkillsV4;

  /**
   * Starts authenticating before a request needs it. Under Workload Identity
   * Federation, this exchanges the identity token now unless a usable access
   * token is cached, so a request made after other setup work doesn't wait for
   * the exchange. Requests made meanwhile share the same exchange.
   *
   * Resolves once the exchange settles and never rejects: if it fails, the next
   * request tries again and reports the error. Does nothing when the provider
   * authenticates with an API key or auth token.
   */
  prefetchCredentials(): Promise<void>;

  /**
   * Anthropic-specific computer use tool.
   */
  tools: typeof anthropicTools;
}

export interface AnthropicProviderSettings {
  /**
   * Use a different URL prefix for API calls, e.g. to use proxy servers.
   * The default prefix is `https://api.anthropic.com/v1`.
   */
  baseURL?: string;

  /**
   * API key that is being send using the `x-api-key` header.
   * It defaults to the `ANTHROPIC_API_KEY` environment variable.
   * Only one of `apiKey` or `authToken` is required.
   */
  apiKey?: string;

  /**
   * Auth token that is being sent using the `Authorization: Bearer` header.
   * It defaults to the `ANTHROPIC_AUTH_TOKEN` environment variable.
   * Only one of `apiKey` or `authToken` is required.
   */
  authToken?: string;

  /**
   * Authenticate with Workload Identity Federation instead of a static
   * credential: the workload's OIDC identity token is exchanged for a
   * short-lived Anthropic access token, which is cached and refreshed
   * ahead of expiry and sent using the `Authorization: Bearer` header.
   *
   * Federation is also used when neither `apiKey` nor `authToken` is set,
   * `ANTHROPIC_API_KEY` is unset, and the `ANTHROPIC_FEDERATION_RULE_ID`
   * and `ANTHROPIC_ORGANIZATION_ID` environment variables are set.
   */
  federation?: AnthropicFederationSettings;

  /**
   * Custom headers to include in the requests.
   */
  headers?: Record<string, string>;

  /**
   * Custom fetch implementation. You can use it as a middleware to intercept requests,
   * or to provide a custom fetch implementation for e.g. testing.
   */
  fetch?: FetchFunction;

  generateId?: () => string;

  /**
   * Custom provider name
   * Defaults to 'anthropic.messages'.
   */
  name?: string;
}

/**
 * Create an Anthropic provider instance.
 */
export function createAnthropic(
  options: AnthropicProviderSettings = {},
): AnthropicProvider {
  const baseURL =
    normalizeBaseURL(
      loadOptionalSetting({
        settingValue: options.baseURL,
        environmentVariableName: 'ANTHROPIC_BASE_URL',
      }),
    ) ?? ANTHROPIC_API_VERSIONED_URL;

  const providerName = options.name ?? 'anthropic.messages';
  const supportedUrls = {
    'image/*': [/^https?:\/\/.*$/],
    'application/pdf': [/^https?:\/\/.*$/],
  };

  // Only error if both are explicitly provided in options
  if (options.apiKey && options.authToken) {
    throw new InvalidArgumentError({
      argument: 'apiKey/authToken',
      message:
        'Both apiKey and authToken were provided. Please use only one authentication method.',
    });
  }

  if (options.federation != null && (options.apiKey || options.authToken)) {
    throw new InvalidArgumentError({
      argument: 'federation',
      message:
        'federation cannot be combined with apiKey or authToken. Please use only one authentication method.',
    });
  }

  const userAgent = `ai-sdk/anthropic/${VERSION}`;

  // An explicit credential wins over federation; among environment variables
  // the API key wins, matching the Anthropic SDKs.
  const useFederation =
    options.federation != null ||
    (options.apiKey == null &&
      options.authToken == null &&
      loadOptionalSetting({
        settingValue: undefined,
        environmentVariableName: 'ANTHROPIC_API_KEY',
      }) == null &&
      hasFederationEnvironment());

  const federationTokenProvider = useFederation
    ? new AnthropicFederationTokenProvider({
        settings: options.federation ?? {},
        baseURL,
        fetch: options.fetch,
        userAgent,
      })
    : undefined;

  const fetch =
    federationTokenProvider != null
      ? withFederationRetry({
          fetch: options.fetch,
          tokenProvider: federationTokenProvider,
        })
      : options.fetch;

  const getAuthHeaders = async (): Promise<Record<string, string>> => {
    if (federationTokenProvider != null) {
      return {
        Authorization: `Bearer ${await federationTokenProvider.getToken()}`,
        'anthropic-beta': ANTHROPIC_OAUTH_BETA,
      };
    }

    return options.authToken
      ? { Authorization: `Bearer ${options.authToken}` }
      : {
          'x-api-key': loadApiKey({
            apiKey: options.apiKey,
            environmentVariableName: 'ANTHROPIC_API_KEY',
            description: 'Anthropic',
          }),
        };
  };

  const getHeaders = async () => {
    const authHeaders = await getAuthHeaders();
    const customHeaders = normalizeHeaders(options.headers);

    return withUserAgentSuffix(
      {
        'anthropic-version': '2023-06-01',
        ...authHeaders,
        ...customHeaders,
        'anthropic-beta': mergeAnthropicBetas(
          authHeaders['anthropic-beta'],
          customHeaders['anthropic-beta'],
        ),
      },
      userAgent,
    );
  };

  const languageModelConfig = {
    provider: providerName,
    baseURL,
    headers: getHeaders,
    fetch,
    generateId: options.generateId ?? generateId,
    supportedUrls: () => supportedUrls,
  };

  const createChatModel = (modelId: AnthropicModelId) =>
    new AnthropicLanguageModel(modelId, languageModelConfig);

  const createBatch = () =>
    new AnthropicBatch({
      provider: `${providerName.replace(/\.messages$/, '')}.batch`,
      config: languageModelConfig,
      supportedUrls,
    });

  const createSkills = () =>
    new AnthropicSkills({
      provider: `${providerName.replace('.messages', '')}.skills`,
      baseURL,
      headers: getHeaders,
      fetch,
    });

  const provider = function (modelId: AnthropicModelId) {
    if (new.target) {
      throw new Error(
        'The Anthropic model function cannot be called with the new keyword.',
      );
    }

    return createChatModel(modelId);
  };

  provider.specificationVersion = 'v4' as const;
  provider.languageModel = createChatModel;
  provider.chat = createChatModel;
  provider.messages = createChatModel;
  provider.evaluationModel = (modelId: AnthropicModelId) =>
    new EvaluationLanguageModel({
      model: createChatModel(modelId),
      provider: `${providerName.replace(/\.messages$/, '')}.evaluation`,
    });
  provider.experimental_batch = createBatch;

  provider.embeddingModel = (modelId: string) => {
    throw new NoSuchModelError({ modelId, modelType: 'embeddingModel' });
  };
  provider.textEmbeddingModel = provider.embeddingModel;
  provider.imageModel = (modelId: string) => {
    throw new NoSuchModelError({ modelId, modelType: 'imageModel' });
  };

  provider.files = () =>
    new AnthropicFiles({
      provider: providerName,
      baseURL,
      headers: getHeaders,
      fetch,
    });

  provider.skills = createSkills;

  provider.prefetchCredentials = async () => {
    await federationTokenProvider?.getToken().catch(() => undefined);
  };

  provider.tools = anthropicTools;

  return provider;
}

/**
 * Default Anthropic provider instance.
 */
export const anthropic = createAnthropic();
