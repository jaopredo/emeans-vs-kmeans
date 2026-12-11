import argparse
from src.commands import CommandManager
from loguru import logger


if __name__ == "__main__":
    logger.info("Program initialized")
    argument_parser = argparse.ArgumentParser(description="E-Means vs K-Means")

    command_manager = CommandManager(argument_parser)
    command_manager.configure_commands()
    logger.success("Commands configured")

    args = argument_parser.parse_args()
    args_dict = vars(args)

    logger.info("Starting passed command")

    command_manager.run(command_arguments=args_dict)
