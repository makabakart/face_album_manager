from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol


@dataclass(slots=True)
class PluginInfo:
    name: str
    version: str
    capability: str


class MediaPlugin(Protocol):
    info: PluginInfo

    def is_enabled(self) -> bool:
        ...


class PluginRegistry:
    def __init__(self) -> None:
        self._plugins: list[MediaPlugin] = []

    def register(self, plugin: MediaPlugin) -> None:
        self._plugins.append(plugin)

    def list_plugins(self) -> list[PluginInfo]:
        return [plugin.info for plugin in self._plugins if plugin.is_enabled()]
