import { getCurrentInstance, onBeforeUnmount, ref, readonly, type Ref } from 'vue'
import type { CharacterProfile, ChapterScript, PageContent } from '@/api/continuation'
import * as continuationApi from '@/api/continuation'
import type { V2ContinuationSceneReference, V2ContinuationScriptAlternative } from '@/api/v2/continuation'

export interface ContinuationState {
    isLoading: Readonly<Ref<boolean>>
    isDataReady: Readonly<Ref<boolean>>
    missingAnalysis: Readonly<Ref<readonly string[]>>
    isSyncingAnalysis: Readonly<Ref<boolean>>
    messageType: Ref<'success' | 'error' | 'info' | ''>
    errorMessage: Ref<string>
    successMessage: Ref<string>

    pageCount: Ref<number>
    styleRefPages: Ref<number>
    continuationDirection: Ref<string>
    episode: Ref<number>
    imageSize: Ref<string>
    sourcePage: Ref<number | undefined>
    editableDialogue: Ref<boolean>
    initialReferenceTokens: Ref<string[]>
    sceneReferences: Ref<V2ContinuationSceneReference[]>

    characters: Ref<CharacterProfile[]>
    hasMoreCharacterForms: Readonly<Ref<boolean>>
    isLoadingMoreCharacterForms: Readonly<Ref<boolean>>
    chapterScript: Ref<ChapterScript | null>
    scriptAlternatives: Ref<V2ContinuationScriptAlternative[]>
    pages: Ref<PageContent[]>
    imageRefreshKey: Ref<number>

    isGeneratingPages: Ref<boolean>

    initializeData: () => Promise<void>
    loadMoreCharacterForms: () => Promise<void>
    syncAnalysisData: () => Promise<void>
    resetState: () => void
    showMessage: (message: string, type: 'success' | 'error' | 'info') => void

    getCharacterImageUrl: (characterName: string) => string
}

export function useContinuationState(bookId: Ref<string | undefined>): ContinuationState {
    const isLoading = ref(false)
    const isDataReady = ref(false)
    const missingAnalysis = ref<string[]>([])
    const isSyncingAnalysis = ref(false)
    const messageType = ref<'success' | 'error' | 'info' | ''>('')
    const errorMessage = ref('')
    const successMessage = ref('')
    let messageTimer: ReturnType<typeof setTimeout> | null = null

    const pageCount = ref(10)
    const styleRefPages = ref(3)
    const continuationDirection = ref('')
    const episode = ref(1)
    const imageSize = ref('1024x1536')
    const sourcePage = ref<number>()
    const editableDialogue = ref(false)
    const initialReferenceTokens = ref<string[]>([])
    const sceneReferences = ref<V2ContinuationSceneReference[]>([])

    const characters = ref<CharacterProfile[]>([])
    const hasMoreCharacterForms = ref(false)
    const isLoadingMoreCharacterForms = ref(false)
    const chapterScript = ref<ChapterScript | null>(null)
    const scriptAlternatives = ref<V2ContinuationScriptAlternative[]>([])
    const pages = ref<PageContent[]>([])
    const isGeneratingPages = ref(false)
    const imageRefreshKey = ref(Date.now())
    let loadedBookId: string | undefined
    let initializeRequestId = 0
    let syncRequestId = 0
    let formPageRequestId = 0
    let characterFormCursor: number | null = null
    let isMounted = true

    function resetLoadedContinuationData(): void {
        isDataReady.value = false
        missingAnalysis.value = []
        isSyncingAnalysis.value = false
        characters.value = []
        characterFormCursor = null
        hasMoreCharacterForms.value = false
        isLoadingMoreCharacterForms.value = false
        formPageRequestId += 1
        chapterScript.value = null
        scriptAlternatives.value = []
        pages.value = []
        pageCount.value = 10
        styleRefPages.value = 3
        continuationDirection.value = ''
        episode.value = 1
        imageSize.value = '1024x1536'
        sourcePage.value = undefined
        editableDialogue.value = false
        initialReferenceTokens.value = []
        sceneReferences.value = []
        isGeneratingPages.value = false
        imageRefreshKey.value = Date.now()
    }

    function clearMessageTimer(): void {
        if (messageTimer) {
            clearTimeout(messageTimer)
            messageTimer = null
        }
    }

    function setMessageState(message: string, type: 'success' | 'error' | 'info', persistent: boolean): void {
        clearMessageTimer()

        messageType.value = type
        if (type === 'error') {
            errorMessage.value = message
            successMessage.value = ''
        } else {
            successMessage.value = message
            errorMessage.value = ''
        }

        if (!persistent) {
            messageTimer = setTimeout(() => {
                messageType.value = ''
                errorMessage.value = ''
                successMessage.value = ''
                messageTimer = null
            }, 3000)
        }
    }

    async function loadCharactersForBook(
        activeBookId: string,
        persistentError: boolean,
        isCurrentRequest: () => boolean
    ): Promise<boolean> {
        if (!activeBookId) return false

        try {
            const charactersResult = await continuationApi.getCharacters(activeBookId)
            if (!isCurrentRequest()) {
                return false
            }
            characters.value = charactersResult.items
            characterFormCursor = charactersResult.nextCursor
            hasMoreCharacterForms.value = characterFormCursor !== null
            imageRefreshKey.value = Date.now()
            if (messageType.value === 'error' && errorMessage.value.startsWith('加载角色失败：')) {
                messageType.value = ''
                errorMessage.value = ''
            }
            return true
        } catch (error) {
            if (isCurrentRequest()) {
                const message = error instanceof Error ? error.message : '网络错误'
                setMessageState(`加载角色失败：${message}`, 'error', persistentError)
            }
            return false
        }
    }

    function mergeCharacterFormPage(nextCharacters: CharacterProfile[]): void {
        const currentByName = new Map(characters.value.map(character => [character.name, character]))
        characters.value = nextCharacters.map(character => {
            const current = currentByName.get(character.name)
            if (!current) return character

            const formIds = new Set(current.forms.map(form => form.form_id))
            return {
                ...character,
                forms: [
                    ...current.forms,
                    ...character.forms.filter(form => !formIds.has(form.form_id)),
                ],
                reference_image: character.reference_image || current.reference_image,
            }
        })
    }

    async function loadMoreCharacterForms(): Promise<void> {
        const activeBookId = bookId.value
        const cursor = characterFormCursor
        if (
            !activeBookId
            || cursor === null
            || !hasMoreCharacterForms.value
            || isLoadingMoreCharacterForms.value
        ) {
            return
        }
        const requestId = ++formPageRequestId
        isLoadingMoreCharacterForms.value = true
        try {
            const charactersResult = await continuationApi.getCharacters(activeBookId, cursor)
            if (!isMounted || requestId !== formPageRequestId || bookId.value !== activeBookId) {
                return
            }
            mergeCharacterFormPage(charactersResult.items)
            characterFormCursor = charactersResult.nextCursor
            hasMoreCharacterForms.value = characterFormCursor !== null
            imageRefreshKey.value = Date.now()
        } catch (error) {
            if (isMounted && requestId === formPageRequestId && bookId.value === activeBookId) {
                const message = error instanceof Error ? error.message : '网络错误'
                showMessage(`加载更多角色形态失败：${message}`, 'error')
            }
        } finally {
            if (isMounted && requestId === formPageRequestId) {
                isLoadingMoreCharacterForms.value = false
            }
        }
    }

    function applySavedContinuationData(data: {
        episode?: number
        script: ChapterScript | null
        script_alternatives?: V2ContinuationScriptAlternative[]
        pages: PageContent[]
        config: {
            page_count?: number
            style_reference_pages?: number
            continuation_direction?: string
            source_page?: number
            editable_dialogue?: boolean
        } | null
        reference_tokens?: string[]
        scene_references?: V2ContinuationSceneReference[]
        image_size?: string
    }): void {
        chapterScript.value = data.script
        scriptAlternatives.value = data.script_alternatives ?? []
        pages.value = data.pages || []
        initialReferenceTokens.value = [...(data.reference_tokens ?? [])]
        sceneReferences.value = data.scene_references ?? []

        pageCount.value = data.config?.page_count ?? 10
        styleRefPages.value = data.config?.style_reference_pages ?? 3
        continuationDirection.value = data.config?.continuation_direction ?? ''
        episode.value = data.episode ?? 1
        imageSize.value = data.image_size ?? '1024x1536'
        sourcePage.value = data.config?.source_page
        editableDialogue.value = data.config?.editable_dialogue ?? false
    }

    function applyPreparationResult(result: {
        ready?: boolean
        message?: string
        missing?: string[]
    }, persistentMessage: boolean = true): void {
        isDataReady.value = Boolean(result.ready)
        missingAnalysis.value = result.missing ?? []

        if (!result.ready && result.message && !missingAnalysis.value.length) {
            setMessageState(result.message, 'error', persistentMessage)
            return
        }

        if (result.ready && messageType.value === 'error' && errorMessage.value && !errorMessage.value.startsWith('加载角色失败：')) {
            messageType.value = ''
            errorMessage.value = ''
        }
    }

    async function initializeData() {
        const activeBookId = bookId.value
        if (!activeBookId) return
        const requestId = ++initializeRequestId
        syncRequestId += 1
        const isCurrentRequest = () => isMounted && requestId === initializeRequestId && bookId.value === activeBookId

        clearMessageTimer()

        isLoading.value = true
        messageType.value = ''
        errorMessage.value = ''
        successMessage.value = ''
        if (loadedBookId !== activeBookId) {
            resetLoadedContinuationData()
            loadedBookId = activeBookId
        }

        try {
            const result = await continuationApi.prepareContinuation(activeBookId)
            if (!isCurrentRequest()) {
                return
            }

            applySavedContinuationData(result.saved_data)
            applyPreparationResult(result)
            if (result.ready || result.saved_data.has_data) {
                await loadCharactersForBook(activeBookId, true, isCurrentRequest)
            }
        } catch (error) {
            if (isCurrentRequest()) {
                const message = error instanceof Error ? error.message : '网络错误'
                setMessageState(`初始化数据失败：${message}`, 'error', true)
            }
        } finally {
            if (isCurrentRequest()) {
                isLoading.value = false
            }
        }
    }

    async function syncAnalysisData() {
        const activeBookId = bookId.value
        if (!activeBookId || isSyncingAnalysis.value) return
        const requestId = ++syncRequestId
        const isCurrentRequest = () => isMounted && requestId === syncRequestId && bookId.value === activeBookId

        const hasContinuationPayload = Boolean(chapterScript.value) || pages.value.length > 0
        isSyncingAnalysis.value = true

        try {
            const result = await continuationApi.syncContinuationAnalysis(activeBookId)
            if (!isCurrentRequest()) {
                return
            }

            applyPreparationResult(result)
            const charactersLoaded = await loadCharactersForBook(activeBookId, true, isCurrentRequest)

            if (!result.ready) {
                return
            }

            if (charactersLoaded) {
                const successText = hasContinuationPayload
                    ? '已同步到最新分析数据，现有续写内容已保留'
                    : (result.message || '分析数据同步完成')
                showMessage(successText, 'success')
            }
        } catch (error) {
            if (isCurrentRequest()) {
                const message = error instanceof Error ? error.message : '网络错误'
                setMessageState(`同步分析数据失败：${message}`, 'error', true)
            }
        } finally {
            if (isCurrentRequest()) {
                isSyncingAnalysis.value = false
            }
        }
    }

    function resetState() {
        loadedBookId = undefined
        initializeRequestId += 1
        syncRequestId += 1
        formPageRequestId += 1
        clearMessageTimer()
        isLoading.value = false
        messageType.value = ''
        errorMessage.value = ''
        successMessage.value = ''
        resetLoadedContinuationData()
    }

    function showMessage(message: string, type: 'success' | 'error' | 'info' = 'info') {
        setMessageState(message, type, false)
    }

    function getCharacterImageUrl(characterName: string): string {
        return characters.value.find(character => character.name === characterName)?.reference_image ?? ''
    }

    if (getCurrentInstance()) {
        onBeforeUnmount(() => {
            isMounted = false
            initializeRequestId += 1
            syncRequestId += 1
            formPageRequestId += 1
            clearMessageTimer()
        })
    }

    return {
        isLoading: readonly(isLoading),
        isDataReady: readonly(isDataReady),
        missingAnalysis: readonly(missingAnalysis),
        isSyncingAnalysis: readonly(isSyncingAnalysis),
        messageType,
        errorMessage,
        successMessage,

        pageCount,
        styleRefPages,
        continuationDirection,
        episode,
        imageSize,
        sourcePage,
        editableDialogue,
        initialReferenceTokens,
        sceneReferences,

        characters,
        hasMoreCharacterForms: readonly(hasMoreCharacterForms),
        isLoadingMoreCharacterForms: readonly(isLoadingMoreCharacterForms),
        chapterScript,
        scriptAlternatives,
        pages,
        imageRefreshKey,

        isGeneratingPages,

        initializeData,
        loadMoreCharacterForms,
        syncAnalysisData,
        resetState,
        showMessage,

        getCharacterImageUrl
    }
}
